"""Native evaluation: only degraded images enter the model; full GoPro by default."""
from .runtime import register,source_digest


def main():
    import evaluate_experiment as shared
    from utils import evaluation_progress
    register()
    previous=evaluation_progress.evaluation_protocol
    def protocol(args,variant):
        result=previous(args,variant)
        result['structure_matching_source_sha256']=source_digest()
        return result
    shared.evaluation_protocol=protocol
    shared.main()


if __name__=='__main__':main()
