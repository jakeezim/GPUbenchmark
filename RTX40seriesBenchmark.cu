#include <cstdio>
#include <cstdlib>
#include <vector>
#include <algorithm>
#include <cuda_runtime.h>
#include <cublas_v2.h>
#include <cmath>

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






/*
* Get device info for card type, compute sm's, 
* cuda cores, clock, vram, etc. (ONLY 40 SERIES CARDS)
*/

constexpr int kAdaMajor = 8;
constexpr int kAdaMinor = 9;
constexpr int kAdaCoresPerSM = 128;

struct DeviceInfo {
    int smCount;
    int cudaCore;
    double clockSpeed;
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
    check(cudaDeviceGetAttribute(&clockKHz, cudaDevAttrClockRate, dev), 
          "cudaDeviceGetAttribute (clock rate)");
    
    int busWidth = 0;
    check(cudaDeviceAttribute(&busWidth,
                              cudaDevAttrGlobalMemoryBusWidth, dev),
          "cudaDeviceGetAttrivute (bus width)");
    
    DeviceInfo info;

    info.smCount = prop.multiProcessorCount;
    info.cudaCores = kAdaCoresPerSM * info.smCount;
    info.clockGHz = clockKHz * 1000000;

    info.peakGflops = info.cudaCores * info.clockGHz * 2.0;

    std::printf("-------------------------------------\n");
    std::printf(" GPU Device:               %s\n", prop.name);
    std::printf(" Compute capability:  %d.%d\n", prop.major, prop.minor);
    std::printf(" SMs:                 %d\n", info.smCount);
    std::printf(" CUDA cores:          %d\n", info.cudaCores);
    std::printf(" Clock Speed:         %.2f GHz\n", info.clockGHz);
    std::printf(" VRAM:                %.1f GB\n", prop.totalGlobalMem / std::pow(1024.0, 3));
    std::printf(" Memory bus width:    %d-bit\n", busWidth);
    std::printf(" Theoretical FP:      %.0f GFLOPS\n", info.peakGflops);
    std::printf("-------------------------------------\n");
    return info;

}

