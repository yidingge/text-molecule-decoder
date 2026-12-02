from core.deepspeed_pipeline import DeepSpeedTrainValPipeline
from set_args import get_args


if __name__ == "__main__":
    cfg = get_args()

    pipeline = DeepSpeedTrainValPipeline(config=cfg)
    pipeline.run()
