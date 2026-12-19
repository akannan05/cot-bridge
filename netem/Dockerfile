FROM alpine:3.22
RUN apk add --no-cache iproute2-tc py3-yaml python3
WORKDIR /netem
COPY relay.py profiles.yaml ./
ENTRYPOINT ["python3", "relay.py"]
