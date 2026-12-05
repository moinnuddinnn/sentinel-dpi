import hmac, math, os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import grpc
import sentinel_pb2 as pb
import sentinel_pb2_grpc as rpc
from model import load, normalize


class Risk(rpc.RiskServicer):
    def __init__(self):
        self.model, self.digest = load(Path(__file__).with_name("weights.json"))
        self.token = os.environ["INTERNAL_TOKEN"]

    def Score(self, request, context):
        token = dict(context.invocation_metadata()).get("authorization", "")
        if not hmac.compare_digest(token, self.token):
            context.abort(
                grpc.StatusCode.UNAUTHENTICATED, "service credential required"
            )
        raw = [
            request.recent_failures,
            request.device_age_hours,
            request.device_neighbors,
            request.institution_neighbors,
        ]
        if not all(math.isfinite(v) and v >= 0 for v in raw) or max(raw[2:]) > 1:
            return pb.Assessment(digest=self.digest, abstain=True)
        score = float(self.model.forward(normalize([raw]))[0].item())
        return pb.Assessment(digest=self.digest, probability=score)


if __name__ == "__main__":
    server = grpc.server(ThreadPoolExecutor(max_workers=4), maximum_concurrent_rpcs=16)
    rpc.add_RiskServicer_to_server(Risk(), server)
    if not server.add_insecure_port(os.getenv("RISK_LISTEN", "127.0.0.1:50051")):
        raise RuntimeError("risk listener unavailable")
    server.start()
    server.wait_for_termination()
