FROM mcr.microsoft.com/dotnet/runtime:9.0-bookworm-slim AS runtime
FROM python:3.12-bookworm
COPY --from=runtime /usr/share/dotnet /opt/dotnet
