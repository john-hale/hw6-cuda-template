# CS 4373/6373 — High Performance Computing
## Homework 6: GPU Programming with CUDA
### Exercises 6.7, 6.9a, and 6.9b — Student Instructions

**Due:** [INSERT DATE]
**Points:** 100 total
**Code submission:** GitHub Classroom (push your completed source files)
**Written report:** Harvey (PDF)

---

## Overview

You will implement two CUDA exercises from Chapter 6 of Pacheco (2e),
run them on the Nautilus GPU cluster, and document your results.

| Exercise | Topic | Points |
|----------|-------|--------|
| 6.7 | Multi-level trapezoidal rule reduction | 50 |
| 6.9a | Compile-time macro optimization | 20 |
| 6.9b | Integer division -> right-shift optimization | 20 |
| Written report | Analysis and discussion questions | 10 |

**Important split:** your code is graded from GitHub Classroom.
Your timing results, graphs, and discussion answers go in the PDF
report on Harvey. The instructor will run your submitted code on
Nautilus to verify correctness and collect timing data.

---

## Required Reading (do this first)

- Pacheco §6.10-6.13 (trapezoidal rule CUDA implementations)
- The reference files in `src/`: `cuda_trap1.cu`, `cuda_trap2a.cu`,
  `cuda_trap2b.cu`, `cuda_trap3a.cu`, `cuda_trap3b.cu`
- The starter files: `src/ex6_7.cu` and `src/ex6_9.cu`
- The TODO comments in both starter files

---

## Part 1: Set Up Your Environment

### Step 1.1 — Accept the GitHub Classroom Assignment

Click the invitation link provided by your instructor. A private
repository will be created for you. Clone it to your local machine:

```bash
git clone https://github.com/YOUR_ORG/hw6-cuda-YOUR_USERNAME.git
cd hw6-cuda-YOUR_USERNAME
```

### Step 1.2 — Find Your NRP Username

You will need this to fill in the pod YAML. Run:
```bash
kubectl auth whoami
```
or:
```bash
kubectl config view --minify -o jsonpath='{.users[0].name}'
```

### Step 1.3 — Create a GitHub Personal Access Token (PAT)

You will need this to clone your private repo from inside a Nautilus
pod. Create a classic PAT with `repo` scope:

1. Go to github.com -> Settings -> Developer settings ->
   Personal access tokens -> Tokens (classic)
2. Click **Generate new token (classic)**
3. Set expiration to at least 30 days beyond the assignment due date
4. Check the **repo** scope
5. Click **Generate token** and **copy it immediately** -- you cannot
   see it again

Store it somewhere safe. Never commit it to any file in your repo.

### Step 1.4 — Verify Your Nautilus Access

```bash
kubectl get pods -n tandy-hpc
```

Expected: `No resources found in tandy-hpc namespace.`
If you see a Forbidden error, contact the instructor.

---

## Part 2: Launch a GPU Pod on Nautilus

### Step 2.1 — Edit the Pod YAML

Open `k8s/gpu-dev-pod.yaml` and change the user label to your NRP
username (from Step 1.2):

```yaml
labels:
  user: CHANGE_TO_YOUR_NRP_USERNAME    # edit this
```

### Step 2.2 — Launch the Pod

```bash
kubectl apply -f k8s/gpu-dev-pod.yaml -n tandy-hpc
```

Watch until the pod reaches Running status (usually 30-90 seconds):

```bash
kubectl get pods -n tandy-hpc -w
```

Press Ctrl-C once you see `STATUS = Running`.

> **Warning: 6-Hour Time Limit**
> Nautilus enforces a hard 6-hour wall-clock limit on interactive pods.
> The cluster will delete your pod automatically when the limit is
> reached, with no warning.  **Always push your code to GitHub before
> ending a work session**, even if you plan to return later.  Your
> code lives in GitHub, not in the pod -- nothing is lost as long as
> you push.

### Step 2.3 — Open a Shell Inside the Pod

```bash
kubectl exec -it hw6-dev-pod -n tandy-hpc -- /bin/bash
```

Your prompt changes to `root@hw6-dev-pod:/#`.
You are now on the GPU node.

### Step 2.4 — Install Tools and Verify the GPU

```bash
apt-get update && apt-get install -y git make
nvidia-smi
nvcc --version
```

`nvidia-smi` should show a GPU model and driver version.

---

## Part 3: Clone Your Repo and Build Inside the Pod

### Step 3.1 — Configure git

```bash
git config --global user.email "you@example.com"
git config --global user.name  "Your Name"
```

### Step 3.2 — Clone Using Your PAT

Replace `YOUR_TOKEN`, `YOUR_ORG`, and `YOUR_USERNAME` below:

```bash
git clone https://YOUR_TOKEN@github.com/YOUR_ORG/hw6-cuda-YOUR_USERNAME.git \
    /workspace
cd /workspace
```

### Step 3.3 — Build

```bash
make
```

Expected output:

```
==> Building with GPU arch: sm_80
nvcc -arch=sm_80 -O2 -lineinfo -I src -o ex6_7 src/ex6_7.cu
nvcc -arch=sm_80 -O2 -lineinfo -I src -DVERSION=0 -o ex6_9_base src/ex6_9.cu
...
```

The starter code compiles before you add any implementation.
The binaries produce placeholder output until you complete the TODOs.

---

## Part 4: Implement Exercise 6.7

Open `src/ex6_7.cu` and complete the four TODO sections.

### What to implement

**`Warp_sum(float my_val)`** -- copy and adapt from `src/cuda_trap3a.cu`.
Uses `__shfl_down_sync` to reduce across 32 lanes, returning the
correct sum on lane 0.

**`Dev_trap_partial(..., float* partial_sums)`** -- kernel that computes
one partial sum per block and writes it to `partial_sums[blockIdx.x]`.
Uses the two-stage reduction (warp sums -> block sum via warp 0).
No `atomicAdd` here.

**`Dev_reduce(float* vals, int count, float* out)`** -- general-purpose
block reducer. Reads `vals[0..count-1]`, reduces, writes one value per
block to `out[blockIdx.x]`. Out-of-range threads contribute 0.

**`Multi_level_trap_wrapper(...)`** -- chains the kernels until a single
value remains, multiplies by h, and stores the result in `*trap_p`.

### Test it

```bash
make ex6_7
./ex6_7 1048576 -3 3 1024 1024
```

The exact integral of f(x)=x^2+1 from -3 to 3 is **36.0**.

```
CUDA   result : 3.600000e+01
Serial result : 3.600000e+01
```

---

## Part 5: Implement Exercise 6.9

Open `src/ex6_9.cu` and complete `Warp_sum_v1`, `Warp_sum_v2`,
and `Warp_sum_v3`. The kernel and wrapper are already complete.

### Part (a) -- `Warp_sum_v1`
Replace `warpSize/2` with the compile-time macro `WARPSZ_DIV_2`.
Keep `diff = diff/2` unchanged.

### Part (b) -- `Warp_sum_v2`
Replace `diff = diff/2` with `diff >>= 1`.
Declare `diff` as `unsigned`.

### `Warp_sum_v3` -- combine both parts (a) and (b).

### Build and time all variants

```bash
make ex6_9

./ex6_9_base 1048576 -3 3 1024 1024
./ex6_9_a    1048576 -3 3 1024 1024
./ex6_9_b    1048576 -3 3 1024 1024
./ex6_9_ab   1048576 -3 3 1024 1024
```

Record the `avg` GPU time from each run for the timing table in your report.

---

## Part 6: Push Your Code

```bash
cd /workspace
git add src/ex6_7.cu src/ex6_9.cu
git commit -m "Implement exercises 6.7 and 6.9"
git push origin main
```

After pushing, go to your GitHub repo -> **Actions** tab. A green
check confirms your code compiles on GitHub's servers.

---

## Part 7: Delete Your Pod

```bash
exit   # exit the pod shell first

kubectl delete pod hw6-dev-pod -n tandy-hpc
kubectl get pods -n tandy-hpc   # confirm it is gone
```

---

## Written Report (submit via Harvey)

### Section 1 -- Exercise 6.7
- Description of your multi-level reduction design
- How you handled partial sum counts not divisible by block size
- Correctness table: CUDA vs. serial result for at least three values of n
- Timing comparison vs. `cuda_trap3a`

### Section 2 -- Exercise 6.9

| Version | Loop bound | Update | Avg GPU time (s) |
|---------|-----------|--------|------------------|
| Baseline | warpSize/2 | diff/2 | |
| 6.9a | WARPSZ_DIV_2 | diff/2 | |
| 6.9b | warpSize/2 | >>= 1 | |
| Combined | WARPSZ_DIV_2 | >>= 1 | |

Answers to the five discussion questions in `src/ex6_9.cu`.

---

## Grading Rubric

| Component | Pts | How Graded |
|-----------|-----|-----------|
| `ex6_7` compiles (GitHub Actions) | 5 | Autograded |
| `ex6_7` correct result on instructor run | 20 | Nautilus run |
| `ex6_7` uses multi-level reduction | 15 | Code review |
| `ex6_7` timing data in report | 10 | Report |
| `ex6_9` all 4 variants compile | 5 | Autograded |
| `ex6_9` v1/v2/v3 correctly implemented | 15 | Code review |
| `ex6_9` timing table and discussion | 10 | Report |
| Report quality and analysis | 10 | Report |
| Submission policy (code + report) | 10 | Both |

---

## Troubleshooting

**Pod denied with admission webhook error:**
The namespace metadata is incomplete. Notify the instructor to fill
in description, institution, publications, and software fields at
https://nrp.ai/namespaces.

**Pod stays Pending for more than 5 minutes:**
```bash
kubectl describe pod hw6-dev-pod -n tandy-hpc
```
Check Events section. `Insufficient nvidia.com/gpu` means all slots
are busy -- wait or notify the instructor.

**Build fails with `no kernel image available`:**
```bash
nvidia-smi --query-gpu=compute_cap --format=csv,noheader
# e.g. "8.0"
make ARCH=sm_80
```

**`git push` asks for a password:**
Use your GitHub Personal Access Token, not your GitHub account password.

**I lost my work when the pod was deleted:**
If you pushed to GitHub before the 6-hour limit, re-clone inside a
new pod. If you did not push, the work is gone -- this is why pushing
before every break is essential.

---

## Quick kubectl Reference

```bash
# Launch your pod
kubectl apply -f k8s/gpu-dev-pod.yaml -n tandy-hpc

# Watch pod status (Ctrl-C to stop)
kubectl get pods -n tandy-hpc -w

# Open interactive shell
kubectl exec -it hw6-dev-pod -n tandy-hpc -- /bin/bash

# See pod events (use when pod won't start)
kubectl describe pod hw6-dev-pod -n tandy-hpc

# Stream pod logs
kubectl logs -f hw6-dev-pod -n tandy-hpc

# DELETE YOUR POD WHEN DONE
kubectl delete pod hw6-dev-pod -n tandy-hpc
```
