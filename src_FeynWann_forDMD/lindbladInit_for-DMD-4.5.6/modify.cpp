#include <core/Util.h>
#include <core/matrix.h>
#include <core/scalar.h>
#include <core/Random.h>
#include <core/string.h>
#include <dirent.h>
#include <unistd.h>
#include <sys/stat.h>
#include "FeynWann.h"
#include "InputMap.h"


//Mean absolute value of matrix
double mean_abs(const matrix& X)
{	double sum_abs = 0.0;
	const complex* Xdata = X.data();
	for(size_t i=0; i<X.nData(); i++)
		sum_abs += Xdata[i].abs();
	return sum_abs / X.nData();
}

//Elementwise multiply X.conj * Y (used for phase matching)
matrix elementwise_multiply_conj(const matrix& X, const matrix& Y)
{	assert(X.nData() == Y.nData());
	matrix result(Y); //modifiable copy
	complex* resultData = result.data();
	const complex* Xdata = X.data();
	for(size_t i=0; i<X.nData(); i++)
		resultData[i] *= Xdata[i].conj();
	return result;
}

//Copy matrix (transposed to row-major, as in ldbd_data) to buffer
inline void packMatrix(const matrix& X, double* out)
{	matrix Xt = transpose(X);
	memcpy(out, Xt.data(), Xt.nData() * sizeof(complex));
}


//Replace the Wannier E, S, L and v in ldbd_data by DFT ones, matching degenerate subspaces and phases
struct DmdModify
{
	bool dryRun;
	string prefix;
	string inDir;
	string outDir;

	FeynWannParams fwp;
	double mu;
	bool spinorial, haveL;

	size_t nk;
	int nb, dm0, dm1, eph0, eph1; //!< band ranges relative to the start of the probe window
	int nDm, nEph;
	std::vector<vector3<>> k;
	TaskDivision kDivision;
	size_t ikStart, ikStop, nkMine; //!< range and number of selected k-points on this process

	//Per-k records in ldbd_data files (in doubles) and the modified data for k-points on this process:
	static const int nFiles = 5;
	string fnames[nFiles];
	size_t nDoubles[nFiles];
	std::vector<std::vector<double>> data;

	DmdModify(int argc, char** argv)
	{
		InitParams ip = FeynWann::initialize(argc, argv, "Modify ldbd_data to include DFT matrix elements");
		dryRun = ip.dryRun;

		//Get the system parameters:
		InputMap inputMap(ip.inputFilename);
		prefix = inputMap.getString("prefix"); //file prefix to read DFT information from
		inDir = inputMap.getString("inDir", "ldbd_data"); //input ldbd_data directory
		outDir = inputMap.getString("outDir", "ldbd_data_modify"); //output ldbd_data directory
		fwp = FeynWannParams(&inputMap); //need settings like scissor to match energies

		logPrintf("\nInputs after conversion to atomic units:\n");
		logPrintf("prefix = %s\n", prefix.c_str());
		logPrintf("inDir = %s\n", inDir.c_str());
		logPrintf("outDir = %s\n", outDir.c_str());
		fwp.printParams();
		if(outDir == inDir) die("outDir must be different from inDir.\n");
		if(fwp.Bext.length_squared() or fwp.EzExt)
			logPrintf("\nWARNING: Fields in Wannier energies are not included in the DFT ones, which replace them.\n\n");

		//Get key DFT parameters using FeynWann:
		FeynWann fw(fwp);
		mu = fw.mu;
		spinorial = fw.isRelativistic();
		fw.free();
	}

	void run()
	{	readSize();
		if(dryRun)
		{	printKpointList();
			logPrintf("Use JDFTx to generate eigenvals, momenta, L and S (if applicable) for the above kpoints.\n\n");
			logPrintf("Dry run successful: commands are valid and initialization succeeded.\n");
			return;
		}
		updateMatrixElements();
		write();
	}

	void readSize()
	{	//Band ranges from ldbd_size.dat:
		string fname = inDir + "/ldbd_size.dat";
		FILE* fp = fopen(fname.c_str(), "r");
		if(not fp) die("Could not open %s\n", fname.c_str());
		char line[1024];
		fgets(line, sizeof line, fp);
		fgets(line, sizeof line, fp);
		fclose(fp);
		*strchr(line, '#') = 0;
		std::istringstream iss(line);
		std::vector<int> b; int bi;
		while(iss >> bi) b.push_back(bi);
		nb = b[0]; dm0 = b[2]; dm1 = b[3];
		if(b.size() == 11) { eph0 = b[6]; eph1 = b[7]; } //hole scattering only
		else { eph0 = b[4]; eph1 = b[5]; }
		nDm = dm1 - dm0;
		nEph = eph1 - eph0;
		assert(eph0 >= dm0 and eph1 <= dm1);

		//k-points:
		fname = inDir + "/ldbd_kvec.bin";
		nk = fileSize(fname.c_str()) / (3 * sizeof(double));
		k.resize(nk);
		MPIUtil::File fpk;
		mpiWorld->fopenRead(fpk, fname.c_str(), nk * 3 * sizeof(double));
		mpiWorld->freadData(k, fpk);
		mpiWorld->fclose(fpk);
		logPrintf("Read %lu k-points with %d probe, %d dm and %d eph bands.\n", nk, nb, nDm, nEph);

		//Files to be modified:
		haveL = (fileSize((inDir + "/ldbd_lmat.bin").c_str()) > 0);
		fnames[0] = "ldbd_ek.bin";   nDoubles[0] = nb;
		fnames[1] = "ldbd_smat.bin"; nDoubles[1] = spinorial ? 3*nDm*nDm*2 : 0;
		fnames[2] = "ldbd_lmat.bin"; nDoubles[2] = haveL ? 3*nDm*nDm*2 : 0;
		fnames[3] = "ldbd_vmat.bin"; nDoubles[3] = 3*nDm*nb*2;
		fnames[4] = "ldbd_vvec.bin"; nDoubles[4] = nEph*3;

		kDivision.init(nk, mpiWorld);
		kDivision.myRange(ikStart, ikStop);
		nkMine = ikStop-ikStart;
	}

	void printKpointList()
	{	//Write file in bandstruct.kpoints format:
		string fname = prefix + ".kpoints";
		logPrintf("Writing %s ... ", fname.c_str()); logFlush();
		if(mpiWorld->isHead())
		{	FILE* fp = fopen(fname.c_str(), "w");
			fprintf(fp, "kpoint-folding 1 1 1\n");
			fprintf(fp, "symmetries none\n");
			double wk = 1.0 / nk;
			for(const vector3<>& ki: k)
				fprintf(fp, "kpoint %+15.12lf %+15.12lf %+15.12lf %.15le\n",
					ki[0], ki[1], ki[2], wk);
			fclose(fp);
		}
		logPrintf("done.\n");
	}

	void updateMatrixElements()
	{	//Get number of DFT bands from eigenvals size:
		int nBands = int(fileSize((prefix + ".eigenvals").c_str()) / (nk * sizeof(double)));
		if(nBands < nb) die("DFT has fewer bands (%d) than the probe window (%d).\n", nBands, nb);
		size_t sizeE = nBands * sizeof(double); //size per k-point
		size_t sizeP = 3 * nBands * nBands * sizeof(complex); //size per k-point, same for L and S

		//Open all relevant matrix element files:
		MPIUtil::File fpE, fpP, fpL, fpS;
		mpiWorld->fopenRead(fpE, (prefix + ".eigenvals").c_str(), nk * sizeE);
		mpiWorld->fopenRead(fpP, (prefix + ".momenta").c_str(), nk * sizeP);
		if(haveL) mpiWorld->fopenRead(fpL, (prefix + ".L").c_str(), nk * sizeP);
		if(spinorial) mpiWorld->fopenRead(fpS, (prefix + ".S").c_str(), nk * sizeP);

		//Open Wannier matrix element files in ldbd_data:
		MPIUtil::File fpEw, fpSw, fpLw, fpVw;
		mpiWorld->fopenRead(fpEw, (inDir + "/" + fnames[0]).c_str(), nk * nDoubles[0] * sizeof(double));
		if(spinorial) mpiWorld->fopenRead(fpSw, (inDir + "/" + fnames[1]).c_str(), nk * nDoubles[1] * sizeof(double));
		if(haveL) mpiWorld->fopenRead(fpLw, (inDir + "/" + fnames[2]).c_str(), nk * nDoubles[2] * sizeof(double));
		mpiWorld->fopenRead(fpVw, (inDir + "/" + fnames[3]).c_str(), nk * nDoubles[3] * sizeof(double));

		//Process each k-point separately:
		mpiWorld->fseek(fpE, ikStart * sizeE, SEEK_SET);
		mpiWorld->fseek(fpP, ikStart * sizeP, SEEK_SET);
		if(haveL) mpiWorld->fseek(fpL, ikStart * sizeP, SEEK_SET);
		if(spinorial) mpiWorld->fseek(fpS, ikStart * sizeP, SEEK_SET);
		mpiWorld->fseek(fpEw, ikStart * nDoubles[0] * sizeof(double), SEEK_SET);
		if(spinorial) mpiWorld->fseek(fpSw, ikStart * nDoubles[1] * sizeof(double), SEEK_SET);
		if(haveL) mpiWorld->fseek(fpLw, ikStart * nDoubles[2] * sizeof(double), SEEK_SET);
		mpiWorld->fseek(fpVw, ikStart * nDoubles[3] * sizeof(double), SEEK_SET);
		//--- allocate common variables for all DFT input
		diagMatrix E(nBands), Ew(nb);
		std::vector<matrix> P(3, zeroes(nBands, nBands)), L(3, zeroes(nBands, nBands)), S;
		if(spinorial) S.assign(3, zeroes(nBands, nBands));
		//--- and for Wannier input
		std::vector<matrix> PwFull(3), Sw(3), Lw(3);
		//--- collect error statistics in matrix elements
		double maeE = 0.0, maeP = 0.0, maeS = 0.0, maeL = 0.0;
		data.resize(nkMine);
		logPrintf("Updating matrix elements: "); logFlush();
		size_t ikInterval = std::max(1, int(round(nkMine/50.))); //interval for reporting progress
		for(size_t ik=0; ik<nkMine; ik++)
		{
			//Read DFT matrix elements:
			mpiWorld->freadData(E, fpE);
			for(matrix& Pi: P) mpiWorld->freadData(Pi, fpP);
			if(haveL) for(matrix& Li: L) mpiWorld->freadData(Li, fpL);
			if(spinorial) for(matrix& Si: S) mpiWorld->freadData(Si, fpS);

			//Read Wannier matrix elements (stored row-major, S with a factor of 0.5):
			mpiWorld->freadData(Ew, fpEw);
			matrix Xt = zeroes(nDm, nDm), Vt = zeroes(nb, nDm);
			if(spinorial) for(int iDir=0; iDir<3; iDir++)
			{	mpiWorld->freadData(Xt, fpSw);
				Sw[iDir] = 2. * transpose(Xt);
			}
			if(haveL) for(int iDir=0; iDir<3; iDir++)
			{	mpiWorld->freadData(Xt, fpLw);
				Lw[iDir] = transpose(Xt);
			}
			for(int iDir=0; iDir<3; iDir++)
			{	mpiWorld->freadData(Vt, fpVw);
				PwFull[iDir] = transpose(Vt);
			}

			//Shift DFT energies to same scale as FeynWann:
			for(double& Ei: E) Ei -= mu;
			if(fwp.scissor) fwp.applyScissor(E);

			//Align DFT energies with those in data file (find window offsets):
			int probeStart = 0;
			double maeEcur = DBL_MAX;
			for(int bStart=0; bStart<=(nBands - nb); bStart++)
			{	double maeEtest = 0.0;
				for(int b=0; b<nb; b++)
					maeEtest += fabs(E[bStart + b] - Ew[b]);
				maeEtest *= (1.0 / nb);
				if(maeEtest < maeEcur)
				{	maeEcur = maeEtest;
					probeStart = bStart;
				}
			}
			maeE += maeEcur;
			int dmStart = probeStart + dm0; //start of dm window in DFT set
			int dmStop = dmStart + nDm;

			//Select active energy window matrix elements from DFT:
			diagMatrix Eprobe = E(probeStart, probeStart + nb);
			diagMatrix Edm = E(dmStart, dmStop);
			std::vector<matrix> PdmW(3), Pdm(3), Ldm(3), Sdm(3);
			for(int iDir=0; iDir<3; iDir++)
			{	PdmW[iDir] = PwFull[iDir](0, nDm, dm0, dm1); //Wannier version in data file has probe components dropped here
				Pdm[iDir] = P[iDir](dmStart, dmStop, dmStart, dmStop);
				if(haveL) Ldm[iDir] = L[iDir](dmStart, dmStop, dmStart, dmStop);
				if(spinorial) Sdm[iDir] = S[iDir](dmStart, dmStop, dmStart, dmStop);
			}

			//Resolve degeneracies within dm window using all available matrix elements:
			matrix Vdft(eye(nDm)), Vw(eye(nDm)); //matching DFT and Wannier degenerate-subspace rotations
			for(int bStart=0; bStart<nDm;)
			{	int bStop = bStart + 1;
				while(
					(bStop < nDm) and
					(Edm[bStop] < Edm[bStart] + fwp.degeneracyThreshold)
				)
					bStop++;
				int bSize = bStop - bStart; //size of current degenerate subspace
				if(bSize > 1)
				{	//Find best of several random perturbations at resolving degeneracy:
					double deig_best = 0.0; //highest eigenvalue separation introduced by perturbation
					matrix VdftSubBest, VwSubBest;
					for(int iRepeat=0; iRepeat<10; iRepeat++)
					{	matrix Hdft = zeroes(bSize, bSize), Hw = zeroes(bSize, bSize);
						double wSqSum = 0.0;
						for(int iDir=0; iDir<3; iDir++)
						{	//Use P matrix elements:
							double w = Random::normal();
							Hdft += w * Pdm[iDir](bStart, bStop, bStart, bStop);
							Hw += w * PdmW[iDir](bStart, bStop, bStart, bStop);
							wSqSum += w * w;
							//Use S matrix elements if available:
							if(spinorial)
							{	w = Random::normal();
								Hdft += w * Sdm[iDir](bStart, bStop, bStart, bStop);
								Hw += w * Sw[iDir](bStart, bStop, bStart, bStop);
								wSqSum += w * w;
							}
						}
						double normFac = 1.0 / sqrt(wSqSum);
						Hdft *= normFac;
						Hw *= normFac;

						//Diagonalize and check extent of degeneracy resolution:
						diagMatrix EdftSub, EwSub; matrix VdftSub;
						Hdft.diagonalize(VdftSub, EdftSub);
						double deig = DBL_MAX;
						for(int b=0; b<bSize-1; b++)
							deig = std::min(deig, EdftSub[b+1] - EdftSub[b]);
						if(deig > deig_best)
						{	deig_best = deig;
							VdftSubBest = VdftSub;
							Hw.diagonalize(VwSubBest, EwSub);
						}
					}
					Vdft.set(bStart, bStop, bStart, bStop, VdftSubBest);
					Vw.set(bStart, bStop, bStart, bStop, VwSubBest);
				}
				bStart = bStop;
			}

			//Fix relative phases of states (for off-diagonal matrix elements):
			matrix conjProduct = zeroes(nDm, nDm);
			for(int iDir=0; iDir<3; iDir++)
			{	conjProduct += elementwise_multiply_conj(
					dagger(Vdft) * Pdm[iDir] * Vdft,
					dagger(Vw) * PdmW[iDir] * Vw
				);
				if(spinorial)
					conjProduct += elementwise_multiply_conj(
						dagger(Vdft) * Sdm[iDir] * Vdft,
						dagger(Vw) * Sw[iDir] * Vw
					);
			}

			//--- The phase of each off-diagonal element in conjProduct is now the best fit relative phase for that state pair.
			//--- Now find a consistent phase for each state that best matches these pair relative phases.
			std::vector<complex> phase(nDm, complex(1.0)); //WLOG let first state have zero phase (storing cis(phase))
			for(int b1=1; b1<nDm; b1++)
			{	//Reference phase to all previous cases:
				complex conjProductSum;
				for(int b2=0; b2<b1; b2++)
					conjProductSum += phase[b2] * conjProduct(b2, b1);
				if(conjProductSum.abs() > 1e-14)
					phase[b1] = conjProductSum / conjProductSum.abs(); //make unit complex number
			}
			//--- apply unitary rotations and phase together to match DFT to Wannier
			matrix rot = Vdft * matrix(phase) * dagger(Vw);
			for(matrix& Pi: Pdm) Pi = dagger(rot) * Pi * rot;
			if(haveL) for(matrix& Li: Ldm) Li = dagger(rot) * Li * rot;
			if(spinorial) for(matrix& Si: Sdm) Si = dagger(rot) * Si * rot;

			//Replace matrix elements with DFT versions wherever possible:
			std::vector<double>& rec = data[ik];
			size_t nRec = 0;
			for(int iFile=0; iFile<nFiles; iFile++) nRec += nDoubles[iFile];
			rec.resize(nRec);
			double* recPtr = rec.data();
			memcpy(recPtr, Eprobe.data(), nb * sizeof(double));
			recPtr += nDoubles[0];
			for(int iDir=0; iDir<3; iDir++)
			{	maeP += mean_abs(Pdm[iDir] - PdmW[iDir]) / 3;
				if(spinorial)
				{	maeS += mean_abs(Sdm[iDir] - Sw[iDir]) / 3;
					packMatrix(0.5 * Sdm[iDir], recPtr + iDir*nDm*nDm*2);
				}
				if(haveL)
				{	maeL += mean_abs(Ldm[iDir] - Lw[iDir]) / 3;
					packMatrix(Ldm[iDir], recPtr + nDoubles[1] + iDir*nDm*nDm*2);
				}
				PwFull[iDir].set(0, nDm, dm0, dm1, Pdm[iDir]); //only the dm x dm block is replaced
				packMatrix(PwFull[iDir], recPtr + nDoubles[1] + nDoubles[2] + iDir*nDm*nb*2);
			}
			double* vvec = recPtr + nDoubles[1] + nDoubles[2] + nDoubles[3];
			for(int b=eph0; b<eph1; b++)
				for(int iDir=0; iDir<3; iDir++)
					vvec[(b-eph0)*3 + iDir] = Pdm[iDir](b-dm0, b-dm0).real();

			//Print progress:
			if((ik+1)%ikInterval==0) { logPrintf("%d%% ", int(round((ik+1)*100./nkMine))); logFlush(); }
		}
		logPrintf("done.\n"); logFlush();

		//Report matrix element error statistics:
		mpiWorld->allReduce(maeE, MPIUtil::ReduceSum); maeE /= nk; logPrintf("MAE(E): %le\n", maeE);
		mpiWorld->allReduce(maeP, MPIUtil::ReduceSum); maeP /= nk; logPrintf("MAE(P): %le\n", maeP);
		if(spinorial) { mpiWorld->allReduce(maeS, MPIUtil::ReduceSum); maeS /= nk; logPrintf("MAE(S): %le\n", maeS); }
		if(haveL) { mpiWorld->allReduce(maeL, MPIUtil::ReduceSum); maeL /= nk; logPrintf("MAE(L): %le\n", maeL); }

		//Close matrix element files:
		mpiWorld->fclose(fpE);
		mpiWorld->fclose(fpP);
		if(haveL) mpiWorld->fclose(fpL);
		if(spinorial) mpiWorld->fclose(fpS);
		mpiWorld->fclose(fpEw);
		if(spinorial) mpiWorld->fclose(fpSw);
		if(haveL) mpiWorld->fclose(fpLw);
		mpiWorld->fclose(fpVw);
	}

	void write()
	{	//Create output directory:
		if(mpiWorld->isHead())
		{	mkdir(outDir.c_str(), 0755);
			for(int iFile=0; iFile<nFiles; iFile++)
				remove((outDir + "/" + fnames[iFile]).c_str());
		}
		MPI_Barrier(MPI_COMM_WORLD);

		//Open files
		#ifdef MPI_SAFE_WRITE
		FILE* fp[nFiles];
		for(int iFile=0; iFile<nFiles; iFile++)
			fp[iFile] = (mpiWorld->isHead() and nDoubles[iFile]) ? fopen((outDir + "/" + fnames[iFile]).c_str(), "w") : NULL; //I/O from world head alone
		#else
		MPIUtil::File fp[nFiles];
		for(int iFile=0; iFile<nFiles; iFile++)
			if(nDoubles[iFile]) mpiWorld->fopenWrite(fp[iFile], (outDir + "/" + fnames[iFile]).c_str()); //I/O collectively from all processes
		#endif

		//Write data:
		logPrintf("Writing %s: ", outDir.c_str()); logFlush();
		size_t ikInterval = std::max(1, int(round(nk/50.))); //interval for reporting progress
		size_t nRec = 0; //size of data for each k-point
		for(int iFile=0; iFile<nFiles; iFile++) nRec += nDoubles[iFile];
		for(size_t ik=0; ik<nk; ik++)
		{	std::vector<double> rec;
			bool isMine = kDivision.isMine(ik);
			if(isMine) rec = data[ik - ikStart];
			#ifdef MPI_SAFE_WRITE
			if(isMine and not mpiWorld->isHead()) //send to head to write:
				mpiWorld->sendData(rec, 0, ik);
			if(mpiWorld->isHead())
			{	if(not isMine) //Recv data to write
				{	rec.resize(nRec);
					mpiWorld->recvData(rec, kDivision.whose(ik), ik);
				}
				const double* recPtr = rec.data();
				for(int iFile=0; iFile<nFiles; iFile++)
				{	if(not nDoubles[iFile]) continue;
					fseek(fp[iFile], ik * nDoubles[iFile] * sizeof(double), SEEK_SET);
					fwrite(recPtr, sizeof(double), nDoubles[iFile], fp[iFile]);
					recPtr += nDoubles[iFile];
				}
			}
			#else
			if(isMine) //Write from each process in parallel:
			{	const double* recPtr = rec.data();
				for(int iFile=0; iFile<nFiles; iFile++)
				{	if(not nDoubles[iFile]) continue;
					mpiWorld->fseek(fp[iFile], ik * nDoubles[iFile] * sizeof(double), SEEK_SET);
					mpiWorld->fwrite(recPtr, sizeof(double), nDoubles[iFile], fp[iFile]);
					recPtr += nDoubles[iFile];
				}
			}
			#endif
			//Print progress:
			if((ik+1)%ikInterval==0) { logPrintf("%d%% ", int(round((ik+1)*100./nk))); logFlush(); }
		}
		logPrintf("done.\n"); logFlush();

		//Close files:
		for(int iFile=0; iFile<nFiles; iFile++)
		{	if(not nDoubles[iFile]) continue;
			#ifdef MPI_SAFE_WRITE
			if(mpiWorld->isHead()) fclose(fp[iFile]);
			#else
			mpiWorld->fclose(fp[iFile]);
			#endif
		}

		//Link remaining files so that outDir is a complete ldbd_data:
		if(mpiWorld->isHead())
		{	char* inReal = realpath(inDir.c_str(), NULL);
			DIR* dir = opendir(inDir.c_str());
			while(struct dirent* entry = readdir(dir))
			{	string name = entry->d_name;
				bool isModified = false;
				for(int iFile=0; iFile<nFiles; iFile++)
					if(name==fnames[iFile] and nDoubles[iFile]) isModified = true;
				if(name=="." or name==".." or isModified) continue;
				if(symlink((string(inReal) + "/" + name).c_str(), (outDir + "/" + name).c_str()))
					logPrintf("Could not link %s (already exists?)\n", name.c_str());
			}
			closedir(dir);
			free(inReal);
		}
	}
};


int main(int argc, char** argv)
{	DmdModify(argc, argv).run();
	FeynWann::finalize();
}
