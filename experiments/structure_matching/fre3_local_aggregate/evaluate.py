"""Evaluation entry point for Fre3 local-aggregation checkpoints."""

from .runtime import register,source_digest


def main():
    import evaluate_experiment as shared
    from utils import evaluation_progress
    register()
    previous=evaluation_progress.evaluation_protocol
    def protocol(args,variant):
        result=previous(args,variant)
        result['fre3_local_aggregate_source_sha256']=source_digest()
        return result
    shared.evaluation_protocol=protocol
    shared.main()


if __name__=='__main__':main()
