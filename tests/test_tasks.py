from tensorflow.keras.layers import (BatchNormalization, Conv2D, Dense,
                                     Dropout, Flatten, MaxPooling2D)

from tasks import CNN


def test_cnn_input_output_shape():
    model = CNN()
    assert model.input_shape == (None, 180, 180, 3)
    assert model.output_shape == (None, 2)


def test_cnn_conv_blocks():
    model = CNN()
    convs = [l for l in model.layers if isinstance(l, Conv2D)]
    assert [c.filters for c in convs] == [128, 256, 512]
    for conv in convs:
        assert conv.kernel_size == (3, 3)
        assert conv.strides == (2, 2)
        assert conv.padding == "same"
        assert conv.activation.__name__ == "relu"

    assert sum(isinstance(l, BatchNormalization) for l in model.layers) == 3
    pools = [l for l in model.layers if isinstance(l, MaxPooling2D)]
    assert len(pools) == 3
    for pool in pools:
        assert pool.pool_size == (3, 3)
        assert pool.strides == (2, 2)


def test_cnn_head():
    model = CNN()
    layers = model.layers
    assert isinstance(layers[-4], Flatten)
    assert isinstance(layers[-3], Dense) and layers[-3].units == 1024
    assert layers[-3].activation.__name__ == "relu"
    assert isinstance(layers[-2], Dropout) and layers[-2].rate == 0.3
    assert isinstance(layers[-1], Dense) and layers[-1].units == 2
    assert layers[-1].activation.__name__ == "softmax"
