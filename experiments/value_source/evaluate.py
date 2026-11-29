"""Native FP32 test evaluator for the value-source study."""
from .runtime import register, source_digest


def main():
    import evaluate_experiment as shared
    previous = shared.evaluation_protocol
    def protocol(args, variant):
        result = previous(args, variant)
        result['value_source_sha256'] = source_digest()
        return result
    register()
    shared.evaluation_protocol = protocol
    try:
        shared.main()
    finally:
        shared.evaluation_protocol = previous


if __name__ == '__main__':
    main()
