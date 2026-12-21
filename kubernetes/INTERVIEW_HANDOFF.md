# Culvert AI Docker and Kubernetes Interview Handoff

## Executive summary

We prepared Culvert AI for repeatable local container testing and future horizontal scaling. The
application is a geospatial research workspace that ranks physically plausible culvert inspection
sites using road geometry, DEM-derived drainage evidence, aerial imagery experiments, and frozen
model artifacts.

Docker testing is implemented and verified. The local Kubernetes configuration is implemented for
`kind`, but a Kubernetes cluster has not yet been created or validated. Nothing has been deployed to
a public cloud platform, and no production model or production environment was changed.

## What was completed

### Docker

- Created `Dockerfile.test` using `python:3.11-slim`.
- Created `.dockerignore` so approximately 15 GB of local data and 4.3 GB of reports are not copied
  into the image.
- Added `docker-compose.test.yml` for a one-command local test.
- Changed the research staging server to accept a `--host` argument. It still defaults to
  `127.0.0.1` locally, while Docker starts it on `0.0.0.0` inside the container.
- Published the container only on `127.0.0.1:8096`, keeping the test private to the workstation.
- Mounted `artifacts`, `data`, `models`, and `reports` read-only.
- Mounted `output` as writable for local exports.
- Added a container health check against the staging homepage.
- Added bounded build, start, verification, load-test, and cleanup scripts.

### Kubernetes preparation

- Created a local `kind` cluster template.
- Created a Kubernetes Deployment with three Culvert AI replicas.
- Created an internal `ClusterIP` Service.
- Added readiness and liveness probes.
- Added CPU and memory requests and limits.
- Added read-only mounts for protected data and model directories.
- Added scripts for creating the cluster, port forwarding, scaling to at most ten replicas,
  testing pod recovery, and cleanup.

## Current validation status

Verified successfully in Docker:

- The container built successfully on Docker Desktop.
- Docker reported the running container as healthy.
- The application homepage returned HTTP 200.
- The Region 8 field-campaign endpoint returned HTTP 200.
- A load test completed 50 of 50 requests successfully with five concurrent requests.
- The Beaver Kill prediction request returned 87 candidate sites across 22 roads.
- That cold geospatial request took approximately 11 seconds after the container was running.
- Shell syntax, Docker Compose configuration, and nine targeted Python tests passed.

Not yet validated:

- The `kind` Kubernetes cluster has not been created.
- Multi-pod load balancing and pod-recovery scripts have not been executed.
- No cloud-managed Kubernetes platform has been used.
- Concurrent review-decision writes have intentionally not been tested.

## Architecture used for local testing

```text
Browser
   |
   | http://127.0.0.1:8096
   v
Docker container
   |-- Culvert AI staging web server
   |-- Python geospatial libraries
   |-- Rasterio / GeoPandas / scikit-learn
   |
   |-- read-only mount: artifacts/
   |-- read-only mount: data/
   |-- read-only mount: models/
   |-- read-only mount: reports/
   `-- writable mount: output/
```

The prepared local Kubernetes architecture is:

```text
Browser
   |
kubectl port-forward
   |
ClusterIP Service
   |
   +-- Culvert AI pod 1
   +-- Culvert AI pod 2
   `-- Culvert AI pod 3
          |
          `-- host-mounted local research data
```

The Kubernetes host mounts are appropriate only for local `kind` testing. A cloud deployment would
replace them with object storage, persistent storage, and managed databases.

## Important troubleshooting lessons

### 1. Container network binding

The staging server originally listened only on `127.0.0.1`. Inside a container, that makes it
reachable only from within the container. We added an explicit `--host` option and start the Docker
version on `0.0.0.0`, while publishing the host port only on workstation localhost.

### 2. Native geospatial dependency

The first Docker run failed with:

```text
ImportError: libexpat.so.1: cannot open shared object file
```

Rasterio's Linux wheel required the Expat runtime library. We added `libexpat1` to the image and
rebuilt it. The container then started and passed its health check.

### 3. Container lifecycle

The cleanup command removes the named test container but does not remove the Docker image. After
cleanup, the application can be restarted without rebuilding by running `start_docker.sh`.

### 4. Heavy geospatial requests

The web interface can load immediately while a DEM/road analysis request takes roughly 10-15
seconds. Health checks therefore test basic service availability, not completion of a full terrain
analysis. Production monitoring should separately track request latency and background-job time.

### 5. Model dependency compatibility

The container logged a scikit-learn warning because a frozen estimator created with version 1.9.0
was loaded with version 1.9.1. The model ran, but a defensible production image should pin the exact
training-time dependency versions and verify model hashes at startup.

## Repository files

```text
Dockerfile.test
.dockerignore
docker-compose.test.yml

kubernetes/
  README.md
  INTERVIEW_HANDOFF.md
  kind-config.template.yaml
  culvert-test.yaml

scripts/container_test/
  common.sh
  check_prerequisites.sh
  build_docker.sh
  start_docker.sh
  stop_docker.sh
  create_cluster.sh
  port_forward.sh
  verify.sh
  load_test.sh
  scale.sh
  test_recovery.sh
  cleanup.sh

tests/
  test_container_scaling_assets.py
```

## Commands used

Build and test Docker:

```bash
cd /Users/Carli/culvert_AI
./scripts/container_test/check_prerequisites.sh
./scripts/container_test/build_docker.sh
./scripts/container_test/start_docker.sh
./scripts/container_test/verify.sh
./scripts/container_test/load_test.sh 200 20
```

Stop the Docker container:

```bash
./scripts/container_test/stop_docker.sh
```

Prepared Kubernetes workflow:

```bash
./scripts/container_test/create_cluster.sh
./scripts/container_test/port_forward.sh
```

From a second terminal:

```bash
./scripts/container_test/verify.sh
./scripts/container_test/load_test.sh 200 20
./scripts/container_test/scale.sh 5
./scripts/container_test/load_test.sh 500 50
./scripts/container_test/test_recovery.sh
```

Cleanup:

```bash
./scripts/container_test/cleanup.sh
```

## Why Kubernetes is useful here

Kubernetes does not improve model accuracy. It addresses operational concerns:

- Running multiple API replicas for concurrent DOT personnel.
- Replacing unhealthy containers.
- Separately scaling interactive API traffic and CPU-intensive candidate-generation workers.
- Defining predictable CPU and memory allocations.
- Rolling out a new application image without modifying frozen model artifacts.
- Providing a foundation for metrics, autoscaling, authentication, and audit logging.

## Current scaling limitation

The application is suitable for read-oriented scaling tests, but review decisions currently use a
local event file. Multiple pods must not write to that file concurrently. Reports are therefore
mounted read-only in the test configuration.

Before multi-user review editing, the write path should move to PostgreSQL/PostGIS with transactions,
reviewer identity, timestamps, evidence provenance, and audit history.

## How this would move to a cloud platform

1. Push the tested image to a private registry such as ECR, ACR, or Artifact Registry.
2. Use EKS, AKS, or GKE rather than local `kind`.
3. Store imagery, DEMs, and exports in object storage instead of host paths.
4. Store roads, candidates, and review decisions in managed PostgreSQL/PostGIS.
5. Run slow terrain and imagery processing through a queue and separate worker Deployment.
6. Add an Ingress or managed load balancer with TLS.
7. Add organization authentication and role-based authorization.
8. Store credentials in a cloud secret manager rather than in the image.
9. Add application metrics, centralized logs, tracing, alerts, and autoscaling.
10. Add CI/CD checks for tests, dependency scanning, image scanning, model hashes, and staged rollout.

## Production hardening still required

- Replace the research `ThreadingHTTPServer` with a production API server and worker model.
- Pin exact Python and native dependency versions.
- Run the container as a non-root user with a read-only root filesystem where practical.
- Add graceful shutdown and request timeouts.
- Add a shared cache for repeated road/terrain requests.
- Move long-running analysis into asynchronous jobs.
- Add rate limits and per-user authorization.
- Use an immutable model package and verify hashes at startup.
- Define recovery, backup, and rollback procedures.
- Conduct load tests using realistic prediction and export workflows, not only a lightweight endpoint.

## Interview-ready STAR explanation

**Situation:** Culvert AI was a local geospatial research application with large DEM, imagery, model,
and report directories. We wanted to evaluate whether it could eventually support multiple DOT
personnel without changing the frozen model or production system.

**Task:** Create a safe, reproducible container test and prepare a local Kubernetes scaling workflow.

**Action:** I containerized the staging application, excluded large data from the image, mounted
protected artifacts read-only, added health checks and resource limits, created a three-replica
Kubernetes Deployment and internal Service, and wrote bounded scripts for build, verification, load,
scaling, recovery, and cleanup. I diagnosed a missing Linux shared library required by Rasterio and
corrected the image. I also documented why the current local review-event file cannot support
concurrent writers.

**Result:** The Docker image became healthy, both web and data endpoints returned HTTP 200, all 50
requests in the initial concurrent test succeeded, and a real Beaver Kill analysis returned 87 sites
across 22 roads. Kubernetes assets are ready for the next local test, but I would not claim Kubernetes
or cloud validation until those tests are actually executed.

## Short interview answer

> I containerized a geospatial ML research application using Docker and prepared a local Kubernetes
> test with three replicas. The main design choice was keeping the large DEM, imagery, reports, and
> frozen models outside the image and mounting protected artifacts read-only. I added health probes,
> resource limits, bounded load tests, scaling and recovery scripts, and local-only networking. During
> testing I diagnosed a Rasterio native-library failure and added the required Expat runtime. Docker
> passed endpoint and concurrent-request checks. The Kubernetes manifests are prepared but not yet
> executed, and I documented that honestly. Before cloud deployment I would replace host mounts with
> object storage, move review writes into PostGIS, separate long-running jobs into workers, pin model
> dependencies, and add authentication, observability, autoscaling, and CI/CD security gates.

## Honest boundary

This work demonstrates containerization and local scaling preparation. It is not evidence of an
independently validated model, a production deployment, or a completed Kubernetes/cloud benchmark.
V7 remains the default model, and no model retraining, production deployment, commit, or push was
performed as part of this container work.
