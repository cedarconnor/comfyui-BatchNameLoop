from .nodes import *

NODE_CLASS_MAPPINGS = {
    "Batch Image Loader": BatchImageLoader,
    "Batch Image Iterator": BatchImageIterator,
    "Batch Image Saver": BatchImageSaver,
    "Batch Image Single Saver": BatchImageSingle,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "Batch Image Loader": "Batch Image Loader",
    "Batch Image Iterator": "Batch Image Iterator",
    "Batch Image Saver": "Batch Image Saver",
    "Batch Image Single Saver": "Batch Image Single Saver",
}

__all__ = ['NODE_CLASS_MAPPINGS', 'NODE_DISPLAY_NAME_MAPPINGS']