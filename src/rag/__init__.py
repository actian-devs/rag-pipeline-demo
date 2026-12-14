import os

# gRPC (the store client) installs fork handlers that run in every subprocess child,
# and with its threads busy they can crash the child before exec — ffmpeg then "fails"
# with SIGTRAP (exit -5) and no stderr. Every child here execs at once, so there is
# nothing for fork support to protect. Must be set before grpc is first imported.
os.environ.setdefault("GRPC_ENABLE_FORK_SUPPORT", "0")
