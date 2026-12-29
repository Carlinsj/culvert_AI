# Culvert AI local Docker and Kubernetes scaling test

This kit runs the research staging application locally. It does not deploy publicly, retrain a
model, or change the production application. Data, reports, models, and artifacts are mounted from
the repository; protected inputs are read-only.

## One-time preparation

1. Open Docker Desktop and wait for the engine to start.
2. Install the remaining local tools if needed:

   ```bash
   brew install kubectl kind
   ```

3. From the repository root, make the helper scripts executable:

   ```bash
   chmod +x scripts/container_test/*.sh
   ```

4. Check the environment and build the image:

   ```bash
   ./scripts/container_test/check_prerequisites.sh
   ./scripts/container_test/build_docker.sh
   ```

## Test one Docker container first

```bash
./scripts/container_test/start_docker.sh
./scripts/container_test/verify.sh
```

Open <http://127.0.0.1:8096>. Stop it with:

```bash
./scripts/container_test/stop_docker.sh
```

The same Docker-only test can also be run with:

```bash
docker compose -f docker-compose.test.yml up --build
```

## Test three Kubernetes replicas

```bash
./scripts/container_test/create_cluster.sh
./scripts/container_test/port_forward.sh
```

Keep the port-forward terminal open. In a second terminal:

```bash
./scripts/container_test/verify.sh
./scripts/container_test/load_test.sh 200 20
./scripts/container_test/scale.sh 5
./scripts/container_test/load_test.sh 500 50
./scripts/container_test/test_recovery.sh
```

The two load-test arguments are request count and concurrency. Local safeguards cap them at 10,000
requests, 200 concurrent requests, and 10 Kubernetes replicas.

## Cleanup

Stop port forwarding with Control-C, then run:

```bash
./scripts/container_test/cleanup.sh
```

The cleanup script only removes the named `culvert-ai-test` container, the named `culvert-test`
cluster, and the generated kind configuration. It does not remove project data or model artifacts.

## Current limitation

`reports` is mounted read-only because the existing evidence-review event file is not safe for
simultaneous writes from multiple replicas. Use this setup to test maps, predictions, read-only
review packets, and exports. Add a shared PostgreSQL/PostGIS database before testing concurrent
review submissions.
