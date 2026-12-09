"""IntriAdapt research inference and reproduction package."""
__version__ = '0.1.0'


def __getattr__(name):
    if name in {'IntriAdapt', 'AdaptConfig'}:
        from .models import AdaptConfig, IntriAdapt
        return {'IntriAdapt': IntriAdapt, 'AdaptConfig': AdaptConfig}[name]
    raise AttributeError(name)
