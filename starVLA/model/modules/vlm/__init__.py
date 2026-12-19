def get_vlm_model(config):
    from .QWen3 import _QWen3_VL_Interface
    return _QWen3_VL_Interface(config)
