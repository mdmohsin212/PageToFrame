# Local example container

Build from the repository root with Docker BuildKit. The Dockerfile-specific ignore file keeps the context limited to source, packaging metadata and the public web assets.

```shell
docker build -f deploy/Dockerfile -t pagetoframe-demo .
docker run --rm -p 127.0.0.1:8000:8000 pagetoframe-demo
```

Open [PageToFrame](http://127.0.0.1:8000/). This image runs the scripted example on CPU. It requires no Drive mount or GPU. [Live uploads](../web/README.md#live-mode) use a separate CUDA process.
