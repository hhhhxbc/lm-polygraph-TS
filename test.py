import hydra
from omegaconf import DictConfig, OmegaConf

from contender_manager import manager


@hydra.main(version_base=None, config_path="config", config_name="test")
def test(cfg: DictConfig) -> None:
    print(OmegaConf.to_yaml(cfg))
    manager(cfg)


if __name__ == "__main__":
    test()
