# CS 4373/6373 — Homework 6: CUDA Exercises
## Instructor Setup and Grading Guide

---

## Architecture Overview

- **GitHub Actions (free runners):** compile-only check on every student
  push. Students get a green/red build badge at zero cost and zero
  configuration complexity. No GPU is available on GitHub's free runners —
  execution happens on Nautilus only.
- **Nautilus:** students run their own code interactively using a GPU pod.
  You run student code at grading time using batch jobs you submit yourself.
- **GitHub Classroom CLI:** bulk-clone all student repos in one command
  for grading.

---

## Phase 1: Create and Push the Template Repository

### 1.1 Prepare the Files Locally

Unzip the assignment package on your Mac. The folder structure that
emerges must be preserved exactly — the Makefile and the GitHub Actions
workflow both depend on specific paths.

```bash
unzip hw6-cuda-exercises.zip
cd pkg1-hw6-cuda
```

Verify the structure looks correct:

```
pkg1-hw6-cuda/
├── src/
│   ├── ex6_7.cu
│   ├── ex6_9.cu
│   ├── timer.h
│   ├── cuda_trap1.cu
│   ├── cuda_trap2a.cu
│   ├── cuda_trap2b.cu
│   ├── cuda_trap3a.cu
│   └── cuda_trap3b.cu
├── k8s/
│   └── gpu-dev-pod.yaml
├── .github/
│   └── workflows/
│       └── build-check.yml
├── Makefile
└── docs/
    ├── student-instructions.md
    └── instructor-setup.md
```

> **Hidden files on macOS:** The `.github/` directory is hidden. Press
> **Command + Shift + .** in Finder to reveal hidden files and confirm
> it is present. You must use git from Terminal to push this package —
> the GitHub web UI cannot upload folders or hidden directories, and
> drag-and-drop will silently lose both.

Add a README.md (not included in the package):

```bash
cat > README.md << 'EOF'
# CS 4373/6373 — HW6: CUDA Exercises 6.7 and 6.9

See [docs/student-instructions.md](docs/student-instructions.md)
for complete step-by-step instructions.
EOF
```

### 1.2 Create an Empty Repo on GitHub

1. Go to github.com → your GitHub Classroom organization →
   **Repositories** → **New**
2. Name it `hw6-cuda-template`
3. Leave it **completely empty** — do not initialize with a README,
   .gitignore, or license (any pre-existing content will cause the
   push in the next step to fail)
4. Click **Create repository**
5. Copy the repo URL from the resulting page
   (e.g. `https://github.com/YOUR_ORG/hw6-cuda-template.git`)

### 1.3 Push the Package to GitHub

From inside the `pkg1-hw6-cuda` directory in Terminal:

```bash
git init
git add .
git commit -m "Initial template"
git remote add origin https://github.com/YOUR_ORG/hw6-cuda-template.git
git branch -M main
git push -u origin main
```

`git add .` captures all files including hidden ones like `.github/`.
This is why Terminal is required — the GitHub web UI cannot see hidden
directories.

If git prompts for credentials, use your GitHub username and a Personal
Access Token as the password (github.com → Settings → Developer settings
→ Personal access tokens → Tokens (classic) → generate one with `repo`
scope).

### 1.4 Verify the Push

Go to `github.com/YOUR_ORG/hw6-cuda-template` and confirm:

- The `src/` folder is visible and contains all `.cu` files
- `.github/workflows/build-check.yml` is present — GitHub shows hidden
  directories in its web UI even though Finder hides them by default
- The `k8s/` folder contains `gpu-dev-pod.yaml`
- The `docs/` folder contains both markdown files

If `.github/workflows/` is missing, the build check CI will never run
for students. That is the single most important thing to confirm.

### 1.5 Enable the Repo as a Template

In the repo on github.com → **Settings** (the gear icon in the top
navigation) → scroll to the **Template repository** checkbox → check it
→ the page saves automatically. This makes the repo selectable as a
template when you create the GitHub Classroom assignment.

### 1.6 Create the GitHub Classroom Assignment

1. Go to classroom.github.com → your classroom → **New assignment**
2. Title: `HW6 - CUDA Exercises 6.7 and 6.9`
3. Assignment type: **Individual**
4. Template repository: search for and select `hw6-cuda-template`
5. Visibility: **Private**
6. Grading: leave autograding tests **empty** — grading is done
   manually on Nautilus
7. Set deadline
8. Click **Create assignment** and copy the invitation link

Distribute the invitation link to students via Canvas or email.

> No GitHub secrets are needed. The build-check workflow uses only the
> free `Jimver/cuda-toolkit` marketplace action and requires no
> credentials.

---

## Phase 2: Nautilus Namespace Setup

### 2.1 Verify the Namespace

```bash
kubectl get namespace tandy-hpc
```

### 2.2 Add Students

Students must register at https://portal.nrp.ai first.

**Via NRP portal (recommended):**
portal.nrp.ai → Namespaces → `tandy-hpc` → Members → Invite →
enter student's NRP-registered email address

**Via kubectl:**
```bash
kubectl create rolebinding STUDENT_NAME-edit \
  --clusterrole=edit \
  --user=STUDENT_NRP_EMAIL \
  -n tandy-hpc
```

The `edit` ClusterRole allows students to create and delete pods but
not modify namespace-level resources or quotas.

### 2.3 Apply Resource Quotas

Limit each user to prevent resource monopolization. Adjust GPU count
based on class size and cluster availability:

```bash
cat <<EOF | kubectl apply -f - -n tandy-hpc
apiVersion: v1
kind: ResourceQuota
metadata:
  name: student-gpu-quota
  namespace: tandy-hpc
spec:
  hard:
    requests.nvidia.com/gpu: "2"
    limits.nvidia.com/gpu: "2"
    requests.memory: "16Gi"
    limits.memory: "32Gi"
    pods: "4"
EOF
```

### 2.4 Communicate the 6-Hour Pod Policy to Students

The cluster enforces a hard 6-hour wall-clock limit on interactive pods.
This is a Nautilus cluster-wide policy you cannot extend. Include this
in your course announcement when distributing the assignment:

> *"Nautilus will delete your GPU pod automatically after 6 hours with
> no warning. Always push your code to GitHub before taking any break.
> Your code lives in GitHub, not in the pod — nothing is lost as long
> as you pushed."*

---

## Phase 3: Monitoring During the Assignment Period

### Check for abandoned pods

Students sometimes forget to delete their pods after finishing work.
Since GPU slots are limited, an abandoned pod blocks other students.
The 6-hour hard limit is a backstop, but proactive cleanup helps.

```bash
# List all pods with user labels and creation times
kubectl get pods -n tandy-hpc -L user \
  --sort-by=.metadata.creationTimestamp

# Force-delete an abandoned pod
kubectl delete pod POD_NAME -n tandy-hpc
```

### Check GPU utilization

Nautilus policy requires >40% GPU utilization for pods requesting GPUs.
Students sitting idle in a shell without running code will be flagged.

```bash
kubectl get pods -n tandy-hpc \
  -o custom-columns='NAME:.metadata.name,GPU:.spec.containers[0].resources.requests.nvidia\.com/gpu,STATUS:.status.phase'
```

Remind students to delete pods when not actively compiling or running.

---

## Phase 4: Grading

### 4.1 Verify Build Status (GitHub Actions)

In GitHub Classroom → your assignment → student list, each student's
repo shows a green ✅ or red ❌ Actions badge reflecting whether their
code compiles cleanly. Check for red badges a day or two before the
deadline so students have time to fix errors.

### 4.2 Bulk-Clone All Student Repos

After the deadline, use the GitHub Classroom CLI to pull every submission
in one command:

```bash
# Install the extension (one-time setup)
gh extension install github/gh-classroom

# Clone all repos for this assignment
# Find ASSIGNMENT_ID in the URL when viewing the assignment in Classroom
# e.g. classroom.github.com/classrooms/CLASSROOM_ID/assignments/ASSIGNMENT_ID
gh classroom clone student-repos --assignment-id ASSIGNMENT_ID

# Repos land in subdirectories organized by student GitHub username
ls
```

### 4.3 Run Student Code on Nautilus

For each student, submit a batch Job that clones their repo, builds,
and runs the test cases. Jobs (not Pods) are the right workload type
here because the script runs to completion and exits — this is fully
compliant with Nautilus policy. Never use `sleep infinity` in a Job.

Save the following as `grade_student.sh` in your working directory:

```bash
#!/bin/bash
# Usage: ./grade_student.sh REPO_URL STUDENT_USERNAME
REPO_URL=$1
USERNAME=$2
JOB_NAME="grade-${USERNAME}-$(date +%s)"

cat <<EOF | kubectl apply -f - -n tandy-hpc
apiVersion: batch/v1
kind: Job
metadata:
  name: ${JOB_NAME}
  namespace: tandy-hpc
spec:
  ttlSecondsAfterFinished: 3600
  backoffLimit: 1
  template:
    spec:
      restartPolicy: Never
      containers:
      - name: grader
        image: nvidia/cuda:12.2.0-devel-ubuntu22.04
        env:
        - name: DEBIAN_FRONTEND
          value: noninteractive
        - name: NVIDIA_VISIBLE_DEVICES
          value: all
        - name: NVIDIA_DRIVER_CAPABILITIES
          value: compute,utility
        command: ["/bin/bash", "-c"]
        args:
        - |
          apt-get update -qq && apt-get install -y -qq git make 2>/dev/null
          echo "=== GPU INFO ==="
          nvidia-smi --query-gpu=name,compute_cap --format=csv,noheader
          echo "=== CLONE ==="
          git clone ${REPO_URL} /workspace
          cd /workspace
          echo "=== BUILD ==="
          ARCH=\$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader \
                 | head -1 | tr -d '.' | sed 's/^/sm_/')
          make ARCH=\$ARCH 2>&1 && echo "BUILD_OK" || echo "BUILD_FAILED"
          echo "=== EX6_7 ==="
          ./ex6_7 1048576 -3 3 1024 1024
          echo "=== EX6_9 baseline ==="
          ./ex6_9_base 1048576 -3 3 1024 1024
          echo "=== EX6_9 part a ==="
          ./ex6_9_a    1048576 -3 3 1024 1024
          echo "=== EX6_9 part b ==="
          ./ex6_9_b    1048576 -3 3 1024 1024
          echo "=== EX6_9 combined ==="
          ./ex6_9_ab   1048576 -3 3 1024 1024
          echo "GRADING_COMPLETE"
        resources:
          requests:
            memory: "4Gi"
            cpu: "2"
            nvidia.com/gpu: "1"
          limits:
            memory: "8Gi"
            cpu: "4"
            nvidia.com/gpu: "1"
EOF

echo "Job submitted: ${JOB_NAME}"
echo "Watch: kubectl get pods -n tandy-hpc -l job-name=${JOB_NAME} -w"
echo "Logs:  kubectl logs -f job/${JOB_NAME} -n tandy-hpc"
```

Make it executable and run it per student:

```bash
chmod +x grade_student.sh

./grade_student.sh \
  https://YOUR_PAT@github.com/YOUR_ORG/hw6-cuda-STUDENT_USERNAME.git \
  STUDENT_USERNAME
```

> **Private repo authentication:** Student repos are private. The
> simplest approach is to use GitHub Classroom's **"Grant read access"**
> option when creating the assignment — this allows your instructor
> GitHub account to read all student forks. Then embed a PAT for your
> instructor account directly in the repo URL as shown above. Generate
> this PAT at github.com → Settings → Developer settings → Personal
> access tokens → Tokens (classic) → `repo` scope. Keep this PAT out
> of any committed file.

### 4.4 Collect Logs

```bash
# Stream in real time while the job runs
kubectl logs -f job/grade-STUDENT_USERNAME-TIMESTAMP -n tandy-hpc

# Save to a file for later review
mkdir -p grades
kubectl logs job/grade-STUDENT_USERNAME-TIMESTAMP -n tandy-hpc \
  > grades/STUDENT_USERNAME.txt
```

### 4.5 Correctness Check

The exact integral of f(x)=x²+1 from −3 to 3 is **36.0**.
With n=1048576 the CUDA result should agree to 4+ decimal places.
Accept any result in [35.99, 36.01].

```bash
grep "CUDA   result" grades/STUDENT_USERNAME.txt
```

### 4.6 Export Grades

GitHub Classroom → Assignment → Download grades CSV → import to Canvas.
Add manual code review and written report scores before uploading.

---

## Phase 5: Grading Rubric

### Exercise 6.7 (50 pts)

| Check | Pts | Method |
|-------|-----|--------|
| Compiles without errors | 5 | GitHub Actions badge |
| `CUDA result` within 0.01 of 36.0 | 20 | Instructor Nautilus run |
| `Dev_trap_partial` writes to array, no global atomicAdd | 10 | Code review |
| `Dev_reduce` implemented correctly | 10 | Code review + run |
| Report: timing comparison vs cuda_trap3a | 5 | Written report |

### Exercise 6.9 (40 pts)

| Check | Pts | Method |
|-------|-----|--------|
| All 4 variants compile | 5 | GitHub Actions badge |
| `Warp_sum_v1` uses `WARPSZ_DIV_2` | 10 | Code review |
| `Warp_sum_v2` uses `unsigned diff >>= 1` | 10 | Code review |
| `Warp_sum_v3` combines both | 5 | Code review |
| Report: timing table + 5 discussion answers | 10 | Written report |

### Written Report (10 pts)

Deduct 2 pts per missing or superficial answer to the 5 discussion
questions in `src/ex6_9.cu`. Deduct 3 pts if the Exercise 6.7 section
has no timing data or no correctness verification.

---

## Common Issues

**Student pod stays Pending:**
```bash
kubectl get pods -n tandy-hpc \
  -o jsonpath='{range .items[*]}{.metadata.name}{"\t"}{.spec.containers[0].resources.requests.nvidia\.com/gpu}{"\n"}{end}'
```
If all slots are occupied by idle pods, delete them and notify students.

**Grading job fails to clone private repo:**
Confirm you used the GitHub Classroom "Grant read access" option and
that your instructor PAT is embedded in the URL as shown in step 4.3.

**Build succeeds on GitHub Actions but fails on Nautilus:**
Usually an arch mismatch. The build-check workflow uses `sm_70` as a
fallback; the Nautilus grading job auto-detects the real arch. If one
compiles and the other does not, the student's code likely uses an API
that requires a higher compute capability than sm_70.

**Student results differ slightly from serial:**
Expected — floating-point addition is not associative. Different
summation orders produce slightly different results. Accept any CUDA
result within 0.01 of 36.0.
