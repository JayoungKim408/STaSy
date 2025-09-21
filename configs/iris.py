from configs.default_tabular_configs import get_default_configs

def get_config():
    config = get_default_configs()

    # Data
    config.data.dataset = "iris"
    config.data.image_size = 7  # 4 features + 3 one-hot target

    # Batching
    config.training.batch_size = 64
    config.eval.batch_size = 1000

    # Training
    training = config.training
    training.sde = 'vesde'
    training.continuous = True
    training.reduce_mean = True
    training.n_iters = 2000        # ↑
    training.epoch = 50            # ↑
    training.tolerance = 1e-3
    training.hutchinson_type = "Rademacher"
    training.retrain_type = "median"

    # Sampling
    sampling = config.sampling
    sampling.method = 'ode'
    sampling.predictor = 'euler_maruyama'
    sampling.corrector = 'none'

    # Model (smaller = more stable on Iris)
    model = config.model
    model.layer_type = 'concatsquash'
    model.name = 'ncsnpp_tabular'
    model.scale_by_sigma = False
    model.ema_rate = 0.9999
    model.activation = 'elu'
    model.nf = 8
    model.hidden_dims = (32, 64, 32)
    model.conditional = True
    model.embedding_type = 'fourier'
    model.fourier_scale = 16
    model.conv_size = 3

    # VESDE noise (narrower)
    model.sigma_min = 0.005
    model.sigma_max = 1.0

    # Test
    test = config.test
    test.n_iter = 1

    # Optimizer
    optim = config.optim
    optim.lr = 2e-3

    return config
