def test_the_8bit_arm_matches_the_adamw_recipe() -> None:
    """The arm only measures quantisation if betas and decay match adamw exactly."""
    from dormouse_train.config_load import load_config
    from dormouse_train.model.model import DormouseModel
    from dormouse_train.optim.eightbit import build_8bit
    from dormouse_train.optim.muon import ADAMW_BETAS

    config = load_config("configs/archive/byte_ab.toml")
    model = DormouseModel(config.model)
    optimizer = build_8bit(model, config)
    betas = {group.get("betas", optimizer.defaults["betas"]) for group in optimizer.param_groups}
    assert all(beta == ADAMW_BETAS for beta in betas)
    decays = [group["weight_decay"] for group in optimizer.param_groups]
    assert 0.0 in decays, "the token table and norms must not decay"
    assert max(decays) > 0.0, "matrices must decay"
