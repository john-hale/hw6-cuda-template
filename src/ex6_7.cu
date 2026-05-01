/* File:     ex6_7.cu
 * Course:   CS 4373/6373 - High Performance Computing
 * Exercise: 6.7 - Multi-Level Trapezoidal Rule Reduction
 *
 * Purpose:  Implement a CUDA trapezoidal rule capable of handling up to
 *           1024 * (2^31 - 1) trapezoids by using a hierarchical
 *           (multi-level) reduction strategy instead of a single global
 *           atomicAdd per block.
 *
 *           Motivating example from the text (n = 2^30 trapezoids):
 *
 *             Stage 1 — Dev_trap_partial:
 *               Launch 2^20 blocks x 2^10 threads.
 *               Each block reduces its threads' f(x) values to one float
 *               using the two-stage warp/block sum from Section 6.13.
 *               Thread 0 of each block writes that sum to partial_sums[blockIdx.x].
 *               No atomicAdd used here.
 *
 *             Stage 2 — Dev_reduce:
 *               Launch 1024 blocks x 1024 threads.
 *               Each block reduces 1024 elements of partial_sums[] -> out[blockIdx.x].
 *
 *             Stage 3 — Dev_reduce again:
 *               Launch 1 block x 1024 threads.
 *               Final reduction -> single result.
 *
 *           Your implementation must handle arbitrary n, blk_ct, th_per_blk
 *           (not just the powers-of-two example above).
 *
 * Compile:  nvcc -arch=sm_XX -O2 -o ex6_7 ex6_7.cu
 *           (XX detected automatically by the Makefile)
 *
 * Run:      ./ex6_7 <n> <a> <b> <blk_ct> <th_per_blk>
 *             n          = number of trapezoids  (e.g. 1048576)
 *             a          = left endpoint         (e.g. -3)
 *             b          = right endpoint        (e.g.  3)
 *             blk_ct     = number of blocks      (e.g. 1024)
 *             th_per_blk = threads per block, must be a multiple of 32
 *                          (e.g. 1024)
 *
 * Notes:
 *   1. f(x) = x^2 + 1  is hardwired.
 *   2. blk_ct * th_per_blk >= n  is required.
 *   3. th_per_blk must be a multiple of warpSize (32).
 *   4. Exact integral of f(x)=x^2+1 from -3 to 3 is 36.0.
 *      Use this to verify correctness.
 *   5. Timing is averaged over ITERS=50 runs.
 *
 * TODO (your work):
 *   - Implement Warp_sum() helper  (copy/adapt from cuda_trap3a.cu)
 *   - Implement Dev_trap_partial() kernel
 *   - Implement Dev_reduce() kernel
 *   - Implement Multi_level_trap_wrapper() host function
 *
 * IPP2 Exercise 6.7 (pp. 366-367)
 */

#include <stdio.h>
#include <stdlib.h>
#include "timer.h"

#define ITERS      50
#define WARPSZ     32
#define MAX_BLKSZ  1024

/* ------------------------------------------------------------------ */
/* Integrand -- callable from host and device                         */
__host__ __device__ float f(float x) {
   return x*x + 1.0f;
}

/* ------------------------------------------------------------------ */
/* TODO: Warp_sum
 * Perform a tree-structured sum of my_val across the 32 threads of a
 * warp using __shfl_down_sync.  Return the correct sum on lane 0.
 * (See Section 6.11.4 and cuda_trap3a.cu for reference.)            */
__device__ float Warp_sum(float my_val) {
   /* TODO */
   return my_val;   /* placeholder -- remove when implemented */
}

/* ------------------------------------------------------------------ */
/* TODO: Dev_trap_partial
 * Each thread computes f(x_i) for its assigned trapezoid index i.
 * Perform the two-stage block reduction:
 *   1. Each warp calls Warp_sum() -> warp result stored to warp_sum_arr[]
 *   2. __syncthreads()
 *   3. Warp 0 reduces warp_sum_arr[] with Warp_sum()
 *   4. Thread 0 writes the block sum to partial_sums[blockIdx.x]
 * No atomicAdd.                                                      */
__global__ void Dev_trap_partial(
      const float  a,             /* in  */
      const float  b,             /* in  */
      const float  h,             /* in  */
      const int    n,             /* in  */
      float*       partial_sums)  /* out : one entry per block */
{
   /* TODO */
}

/* ------------------------------------------------------------------ */
/* TODO: Dev_reduce
 * Reduce vals[0..count-1] using the same two-stage block sum.
 * Thread 0 of each block writes its block sum to out[blockIdx.x].
 * If count is not a multiple of blockDim.x the out-of-range threads
 * should contribute 0.                                               */
__global__ void Dev_reduce(
      const float* vals,   /* in  */
      const int    count,  /* in  */
      float*       out)    /* out */
{
   /* TODO */
}

/* ------------------------------------------------------------------ */
/* TODO: Multi_level_trap_wrapper
 * Host function that:
 *   1. Initialises *trap_p = 0.5*(f(a)+f(b))  (endpoint terms)
 *   2. Computes h = (b-a)/n
 *   3. Calls Dev_trap_partial to get one partial sum per block
 *   4. Repeatedly calls Dev_reduce until a single value remains
 *   5. Multiplies the accumulated sum by h and stores in *trap_p
 * Allocate all intermediate arrays with cudaMallocManaged
 * and free them before returning.                                    */
void Multi_level_trap_wrapper(
      const float a,
      const float b,
      const int   n,
      float*      trap_p,
      const int   blk_ct,
      const int   th_per_blk)
{
   /* TODO */
   *trap_p = 0.0f;   /* placeholder */
}

/* ------------------------------------------------------------------ */
/* Serial reference -- do not modify                                  */
float Serial_trap(const float a, const float b, const int n) {
   float x, h = (b - a) / n;
   float trap = 0.5f * (f(a) + f(b));
   for (int i = 1; i <= n - 1; i++) {
      x = a + i * h;
      trap += f(x);
   }
   return trap * h;
}

/* ------------------------------------------------------------------ */
void Update_stats(double elapsed,
      double* mn, double* mx, double* tot) {
   if (elapsed < *mn) *mn = elapsed;
   if (elapsed > *mx) *mx = elapsed;
   *tot += elapsed;
}

/* ------------------------------------------------------------------ */
void Get_args(int argc, char* argv[],
      int* n_p, float* a_p, float* b_p,
      int* blk_ct_p, int* th_per_blk_p) {
   if (argc != 6) {
      fprintf(stderr,
         "usage: %s <n> <a> <b> <blk_ct> <th_per_blk>\n", argv[0]);
      exit(1);
   }
   *n_p          = strtol(argv[1], NULL, 10);
   *a_p          = strtod(argv[2], NULL);
   *b_p          = strtod(argv[3], NULL);
   *blk_ct_p     = strtol(argv[4], NULL, 10);
   *th_per_blk_p = strtol(argv[5], NULL, 10);

   if (*n_p > (long)(*blk_ct_p) * (*th_per_blk_p)) {
      fprintf(stderr, "Error: blk_ct * th_per_blk must be >= n\n");
      exit(1);
   }
   if (*th_per_blk_p % WARPSZ != 0) {
      fprintf(stderr,
         "Error: th_per_blk must be a multiple of %d\n", WARPSZ);
      exit(1);
   }
}

/* ------------------------------------------------------------------ */
int main(int argc, char* argv[]) {
   int   n, blk_ct, th_per_blk;
   float a, b;
   float *trap_p, strap;
   double start, finish;
   double dmin=1e9, dmax=0.0, dtot=0.0;
   double hmin=1e9, hmax=0.0, htot=0.0;

   Get_args(argc, argv, &n, &a, &b, &blk_ct, &th_per_blk);
   cudaMallocManaged(&trap_p, sizeof(float));

   for (int iter = 0; iter < ITERS; iter++) {
      GET_TIME(start);
      Multi_level_trap_wrapper(a, b, n, trap_p, blk_ct, th_per_blk);
      GET_TIME(finish);
      Update_stats(finish-start, &dmin, &dmax, &dtot);

      GET_TIME(start);
      strap = Serial_trap(a, b, n);
      GET_TIME(finish);
      Update_stats(finish-start, &hmin, &hmax, &htot);
   }

   printf("n=%d  a=%.1f  b=%.1f  blk_ct=%d  th_per_blk=%d\n",
          n, a, b, blk_ct, th_per_blk);
   printf("CUDA   result : %e\n", *trap_p);
   printf("Serial result : %e\n", strap);
   printf("CUDA   times  : min=%e  max=%e  avg=%e s\n",
          dmin, dmax, dtot/ITERS);
   printf("Serial times  : min=%e  max=%e  avg=%e s\n",
          hmin, hmax, htot/ITERS);

   cudaFree(trap_p);
   return 0;
}
