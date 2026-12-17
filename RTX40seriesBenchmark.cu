/**
 * Author: Jacob Zimmerman w/AI Assistance
 * Class: CSIS-335
 * 
 * 
 * This is a benchmark program specifically made for RTX 40 Series GPU's. It will run a few tests
 * that will be compared to NVIDIA's advertised timings.
 */


#include <cstdio>
#include <cstdlib>
#include <vector>
#include <algorithm>
#include <cuda_runtime.h>
#include <cublas_v2.h>
#include <cmath>
#include <cstring>
#include <ctime>

/*
* Test for RTX 40 series cards that use the Ada Lovelace architecture
* has 128 CUDA cores per Streaming Multiprocesssor. 
* 4090 : 128 SM
* 4080 S : 80 SM
* 4080 : 76 SM
* 4070 Ti Super: 66 SM
* 4070 Ti : 60 SM
* 4070 S : 56 SM
* 4060 Ti: 34 SM
* 4060 : 24 SM
*/


constexpr int kAdaMajor = 8;
constexpr int kAdaMinor = 9;
constexpr int kAdaCoresPerSM = 128;

constexpr int warmupRun = 3;
constexpr int timedRun = 1000;

constexpr double bytesPerGB = 1024.0 * 1024.0 * 1024.0;

// Everything is done in a check because it checks for failure along the way.
// If a failure is caught the program terminates with exit(1)

void check(cudaError_t result, const char* CUDArank) {
    if(result != cudaSuccess) {
        std::fprintf(stderr, "CUDA error in %s: %s\n", CUDArank, cudaGetErrorString(result));
        std::exit(1);
    }
}

void check(cublasStatus_t result, const char* CUDArank) {
    if(result != CUBLAS_STATUS_SUCCESS) {
        std::fprintf(stderr, "cuBLAS error in %s: %s\n", CUDArank, cublasGetStatusString(result));
        std::exit(1);
    }
}


void saveResult(const char* gpu, const char* test, double bestMs, double avgMs, 
    double value, const char* unit) {
        std::FILE* file = std::fopen("results40.csv", "a");
        if (file == nullptr) {
            std::printf("could not open results40.csv\n");
            return;
        }

    // ai assistance with this part of results saving if the file is not created     
        std::fseek(file, 0, SEEK_END);
        if (std:: ftell(file) == 0) {
            std::fprintf(file, "timestamp,gpu,test,bestMs,avgMs,result,unit\n");
        }
        
        std::time_t now = std::time(nullptr);
        char timestamp[32];
        std::strftime(timestamp, sizeof(timestamp), "%Y-%m-%d- %H:%M:%S", std::localtime(&now));

        std::fprintf(file, "%s,%s,%s,%.3f,%.3f,%.1f,%s\n", timestamp, gpu, test, bestMs, avgMs, value, unit);
        std::fclose(file);
    }

    void endRun() {
        std::FILE* file = std::fopen("results40.csv", "a");
        if (file == nullptr) {
            return;
        }
        std::fprintf(file, "\n");
        std::fclose(file);
    }

/*
* Get device info for card type, compute sm's, 
* cuda cores, clock, vram, etc. (ONLY 40 SERIES CARDS)
*/



struct DeviceInfo {
    char gpuName[256];
    int smCount;
    int cudaCores;
    double clockGHz;
    double maxGflops;
};



DeviceInfo printDeviceInfo(int devInf) {

// package struct for CUDA toolkit for device info from cuda_runtime.h


    cudaDeviceProp prop;
    check(cudaGetDeviceProperties(&prop, devInf), "cudaGetDeviceProperties");

    if (prop.major != kAdaMajor || prop.minor != kAdaMinor) {
        std::fprintf(stderr, "GPU Unsupported: %s (compute capability %d.%d).\n"
                             "This version only supports RTX 40-series cards. \n",
                              prop.name, prop.major, prop.minor);
        std::exit(1);
    }

    int clockKHz = 0;
    check(cudaDeviceGetAttribute(&clockKHz, cudaDevAttrClockRate, devInf), 
          "cudaDeviceGetAttribute (clock rate)");
    
    int busWidth = 0;
    check(cudaDeviceGetAttribute(&busWidth,
                              cudaDevAttrGlobalMemoryBusWidth, devInf),
          "cudaDeviceGetAttribute (bus width)");
    
    DeviceInfo info;

    info.smCount = prop.multiProcessorCount;
    info.cudaCores = kAdaCoresPerSM * info.smCount;
    info.clockGHz = clockKHz / 1e6;

    info.maxGflops = info.cudaCores * info.clockGHz * 2.0;

    std::printf("-------------------------------------\n");
    std::printf(" GPU Device:               %s\n", prop.name);
    std::printf(" Compute capability:  %d.%d\n", prop.major, prop.minor);
    std::printf(" SMs:                 %d\n", info.smCount);
    std::printf(" CUDA cores:          %d\n", info.cudaCores);
    std::printf(" Clock Speed:         %.2f GHz\n", info.clockGHz);
    std::printf(" VRAM:                %.1f GB\n", prop.totalGlobalMem / std::pow(1024.0, 3));
    std::printf(" Memory bus width:    %d-bit\n", busWidth);
    std::printf(" Theoretical FP:      %.0f GFLOPS\n", info.maxGflops);
    std::printf("-------------------------------------\n");

    return info; 

}

//*******************************************************************************************/                                                                                     
// Test 1: CUDA Core Test                                                                   //
// Multiplication of matrices with cuBLAS. matrix multiply does n * n * n multiply adds.    //
//***************************************************************************************** */                                                                                          

void coreTest (DeviceInfo info)
{
    int n = 16384;
    size_t matrixBytes = (size_t)n * n * sizeof(float);

// claude assisted in how to go about setup of nullptrs
    float *devA = nullptr;
    float *devB = nullptr;
    float *devC = nullptr;


// matrix initialization and memory allocation

    check(cudaMalloc(&devA, matrixBytes), "cudaMalloc (A)");
    check(cudaMalloc(&devB, matrixBytes), "cudaMalloc (B)");
    check(cudaMalloc(&devC, matrixBytes), "cudaMalloc (C)");

// matrix filling. C does not have anything since it is used for output.
    check(cudaMemset(devA, 0, matrixBytes), "cudaMemset (A)");
    check(cudaMemset(devB, 0, matrixBytes), "cudaMemset (B)");

// cuBLAS handle is settings object. Created just this once and pass it to all cuBLAS calls. 
// gets destroyed when finihsed. Similar to FILE* in C.

    cublasHandle_t handle;
    check(cublasCreate(&handle), "cuBLAS created");

    check(cublasSetMathMode(handle, CUBLAS_DEFAULT_MATH), "cuBLAS math mode");

// alpha and beta for mathematical formula
// C = alpha * (A * B) + beta * C
    const float alpha = 1.0f;
    const float beta = 0.0f;

// cublas Sgemm is what does the multiplication on the GPU. It is what is used 
// to measure my core timings.

// claude assist in warmup-run setup structure.

    for (int i = 0; i < warmupRun; i++) {
        check(cublasSgemm(handle, CUBLAS_OP_N, CUBLAS_OP_N, 
            n, n, n, 
            &alpha,
            devA, n, 
            devB, n, 
            &beta, 
            devC, n), 
            "cublasSgemm (warm-up)");
    }

    check(cudaDeviceSynchronize(), "cuda device synchronized");

// event creation that is going to be used for timings

    cudaEvent_t start;
    cudaEvent_t stop;
    check(cudaEventCreate(&start), "cuda event created (start)");
    check(cudaEventCreate(&stop), "cuda event created (stop)");


    float bestMs = 0.0f;
    float totalMs = 0.0f;

    for (int run = 0; run < timedRun; run++) {
        check(cudaEventRecord(start), "cuda event recording starting... ");

        check(cublasSgemm(handle, CUBLAS_OP_N, CUBLAS_OP_N,
            n, n ,n, 
            &alpha,
            devA, n, 
            devB, n, 
            &beta, 
            devC, n), 
            "cublasSgemm (timed runs)");
    

    check(cudaEventRecord(stop), "cuda event recording stopping... ");
    check(cudaEventSynchronize(stop), "cuda event synchronized");


    float elapsedMs = 0.0f;
    check(cudaEventElapsedTime(&elapsedMs, start, stop), "cuda event elapsed time ");

    totalMs += elapsedMs;

    if (run == 0 || elapsedMs < bestMs) {
        bestMs = elapsedMs;
    }
}

    double flops = 2.0 * n * n * n;
    double gflops = flops / (bestMs / 1000.0) / 1e9;


// claude used to format print statements
    std::printf("Matrix multiply (%d x %d): %8.3f ms (avg %8.3f)\n", n , n, 
    bestMs, totalMs/timedRun);
    std::printf("  ->  %.0f GFLOPS  (%.1f%% of peak)\n", gflops, 100.0 * gflops / info.maxGflops);


// memory and event cleanup
        cudaEventDestroy(start);
        cudaEventDestroy(stop);
        cublasDestroy(handle);
        cudaFree(devA);
        cudaFree(devB);
        cudaFree(devC);


        saveResult(info.gpuName, "core_fp32", bestMs, totalMs / timedRun, gflops, "GFLOPS");

}

//************************************************************************************ */
// Test 2: VRAM Test                                                                   //
// Read and write speeds for VRAM                                                      //  
//************************************************************************************ */

//256 is written as a unsigned long long 
void vramTest(DeviceInfo info) {

// 256 MB = 268,435,456 bytes
    size_t bytes = 256ull * 1024 * 1024;

// source & destinations

    char *devSrc = nullptr;
    char *devDst = nullptr;

    //memory allocation

    check(cudaMalloc(&devSrc, bytes), "cudaMalloc (src)");
    check(cudaMalloc(&devDst, bytes), "cudaMalloc (dst)");
    check(cudaMemset(devSrc, 0, bytes), "cudaMemset (src)");


    //warm-up test runs (FOR MEMCPY)
    for (int i = 0; i < warmupRun; i++) {
        check(cudaMemcpy(devDst, devSrc, bytes, cudaMemcpyDeviceToDevice), "cudaMemcpy (test)");
    }
    check(cudaDeviceSynchronize(), "cudaDeviceSynchronize");

    cudaEvent_t start;
    cudaEvent_t stop;
    check(cudaEventCreate(&start), "cudaEventCreate (start)");
    check(cudaEventCreate(&stop), "cudaEventCreate (stop)");

    float bestMs = 0.0f;
    float totalMs = 0.0f;

    // test start

    for (int r = 0; r < timedRun; r++) {
        check(cudaEventRecord(start), "cuda event recording starting... ");

        check(cudaMemcpy(devDst, devSrc, bytes, cudaMemcpyDeviceToDevice), "cudaMemcpy");

        check(cudaEventRecord(stop), "cuda cuda event recording stopping... ");

        check(cudaEventSynchronize(stop), "cuda event synchornized");

        // get times

        float elapsedMs = 0.0f;
        check(cudaEventElapsedTime(&elapsedMs, start, stop), "cuda elapsed time");

        totalMs += elapsedMs;
        if(r == 0 || elapsedMs < bestMs) {
            bestMs = elapsedMs;
        }
    }

   
    

    //bandwith equation = (bytesRead + bytesWrite) / time
    double gbps = (2.0 * bytes) / (bestMs/ 1000.0) / 1e9;

    std::printf("256 MB Copy: %8.3f ms (avg %8.3f)\n", bestMs, totalMs / timedRun);
    std::printf(" %.1f GB/s\n", gbps);


    for (int i = 0; i < warmupRun; i++) {
        check(cudaMemset(devDst, 1, bytes), "cudaMemset (test)");
    }

    check(cudaDeviceSynchronize(), "cudaDeviceSynchronize (write test)");

    float writeBest = 0.0f;
    float writeTotal = 0.0f;

    // test start

    for (int r = 0; r < timedRun; r++) {
        check(cudaEventRecord(start), "cuda event recording starting... ");

        check(cudaMemset(devDst, 1, bytes), "cudaMemset (write timed)");

        check(cudaEventRecord(stop), "cuda event recording stopping... (write)");

        check(cudaEventSynchronize(stop), "cuda event synchornized (write)");

        // get times

        float elapsedMs = 0.0f;
        check(cudaEventElapsedTime(&elapsedMs, start, stop), "cuda elapsed time (write)");

        writeTotal += elapsedMs;
        if(r == 0 || elapsedMs < writeBest) {
            writeBest = elapsedMs;
        }
    }

    double writeGbps = bytes / (writeBest / 1000.0) / 1e9;
    
    std::printf("256 MB Write: %8.3f ms (avg %8.3f)\n", writeBest, writeTotal / timedRun);
    std::printf(" %.1f GB/s\n", writeGbps);

    cudaEventDestroy(start);
    cudaEventDestroy(stop);
    cudaFree(devSrc);
    cudaFree(devDst);

    //ai assistance used to help save results to file
    saveResult(info.gpuName, "vram_copy", bestMs, totalMs / timedRun, gbps, "GB/s");
    saveResult(info.gpuName, "vram_write", writeBest, writeTotal / timedRun, writeGbps, "GB/s");
}




int main(int argc, char* argv[]) {

    bool coreRun = true;
    bool vramRun = true;

    if (argc > 1) {
        if (std::strcmp(argv[1], "core") == 0) {
            vramRun = false;
        } else if (std::strcmp(argv[1], "vram") == 0) {
            coreRun = false;
        } else {
            std::fprintf(stderr, "Usage: %s [core | vram]\n", argv[0]);
            return 1;
        }
    } else {
        std::printf("Select a test:\n");
        std::printf(" 1) CUDA core test\n");
        std::printf(" 2) VRAM test\n");
        std::printf(" 3) both\n");
        std::printf("Choice: ");

        int choice = 0;
        if (std::scanf("%d", &choice) != 1) {
            std::fprintf(stderr, "Invalid input.\n");
            return 1;
        }

        if (choice == 1) {
            vramRun = false;
        } else if (choice == 2) {
            coreRun = false;
        } else if (choice != 3) {
            std::fprintf(stderr, "Invalid choice.\n");
            return 1;
        }
    }

    int deviceCount = 0;
    check(cudaGetDeviceCount(&deviceCount), "cudaGetDeviceCount");
    if (deviceCount == 0) {
        std:: fprintf(stderr, "No NVIDIA GPU Detected.\n");
        return 1;
    }

    int device = 0;
    check(cudaSetDevice(device), "cudaSetDevice");

    DeviceInfo info = printDeviceInfo(device);

    if (coreRun) {
        std::printf("[1] CUDA cores (cuBLAS 32 floating point matrix multiplication)\n");  
        coreTest(info);
    }

    if (vramRun) {
        std::printf("\n[2] VRAM bandwidth (CUDA Memcpy)\n");
        vramTest(info);
    }

    endRun();
    std::printf("\nDone.\n");
    return 0;
}