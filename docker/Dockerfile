FROM rust:1.83-slim AS builder

WORKDIR /app
COPY Cargo.toml Cargo.lock ./
COPY src ./src
COPY tests ./tests
COPY benches ./benches

RUN cargo build --release

FROM debian:bookworm-slim
WORKDIR /app
COPY --from=builder /app/target/release/ /app/bin/
COPY config/default.toml /app/config/default.toml

CMD ["echo", "lodolite library built; run `cargo test --workspace --all-targets` in builder"]
