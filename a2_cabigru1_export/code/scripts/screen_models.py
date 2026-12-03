"""Encoders for the scratch screen: CABiGRU with one factor changed at a time.

``build_cabigru_variant()`` with the default arguments reproduces the encoder of
``deo.models.build_autoencoder_s`` (checked layer by layer in the tests of this screen). Each
entry of VARIANTS changes one factor towards CNNBiGRU:

    F1_frontend     two CNNBiGRU conv blocks (Conv1D k=5, 64 and 128 filters, BatchNorm, GELU,
                    MaxPool) replace [Conv1D k=1 (9 filters) -> MaxPool -> Dense 100 ReLU -> Dropout] x2;
                    the sequence keeps 125 steps
    F2_meanreadout  the last BiGRU returns the sequence and a temporal mean replaces its last state
    F3_width128     128 GRU units per direction instead of 64
    F4_depth2_mean  2 BiGRU layers (the third is removed), temporal-mean readout after attention;
                    compare with F2 to isolate depth
    F5_lightreg     one Dropout 0.2 after the first BiGRU, no other dropout, no L2
    F6_62steps      a third MaxPool before the GRUs: 62 steps instead of 125

Split of F1 (second round):

    F1a_kernel5     CABiGRU front-end with Conv1D kernel 5 instead of 1 (still 9 filters, Dense, Dropout)
    F1b_filters     CABiGRU front-end with 64 and 128 Conv1D filters instead of 9 (kernel 1, Dense, Dropout)
    F1c_batchnorm   CABiGRU front-end with BatchNormalization after each Conv1D
    F1d_nobn        F1 without BatchNormalization
    F1_F5           F1 and F5 together

The attention block is kept in every variant (removing it had no effect, ablation B1).
"""
from tensorflow.keras import layers, models, regularizers

VARIANTS = {
    "F1_frontend": {"front": "cnn"},
    "F2_meanreadout": {"readout": "mean"},
    "F3_width128": {"units": 128},
    "F4_depth2_mean": {"n_gru": 2, "readout": "mean"},
    "F5_lightreg": {"dropout": 0.0, "gru1_dropout": 0.2, "l2": 0.0},
    "F6_62steps": {"pools": 3},
    "F1a_kernel5": {"conv_kernel": 5},
    "F1b_filters": {"conv_filters": (64, 128)},
    "F1c_batchnorm": {"conv_bn": True},
    "F1d_nobn": {"front": "cnn", "cnn_bn": False},
    "F1_F5": {"front": "cnn", "dropout": 0.0, "gru1_dropout": 0.2, "l2": 0.0},
}


def build_cabigru_variant(input_shape=(500, 9), front="cabigru", pools=2, units=64, n_gru=3, readout="last",
                          dropout=0.3, gru1_dropout=None, l2=1e-4, ff_dim=9, fconn_units=100,
                          conv_kernel=1, conv_filters=None, conv_bn=False, cnn_bn=True,
                          name="cabigru_variant_encoder"):
    if n_gru not in (2, 3) or readout not in ("last", "mean") or (n_gru == 2 and readout != "mean"):
        raise ValueError("unsupported n_gru=%r readout=%r" % (n_gru, readout))

    def gru(return_sequences):
        reg = regularizers.l2(l2) if l2 else None
        return layers.Bidirectional(layers.GRU(units, return_sequences=return_sequences, kernel_regularizer=reg))

    def drop(x, rate):
        return layers.Dropout(rate)(x) if rate else x

    inputs = layers.Input(shape=input_shape)
    x = inputs
    if front == "cabigru":
        for filters in conv_filters or (ff_dim, ff_dim):
            x = layers.Conv1D(filters=filters, kernel_size=conv_kernel, padding="same")(x)
            if conv_bn:
                x = layers.BatchNormalization()(x)
            x = layers.MaxPooling1D(pool_size=2)(x)
            x = layers.Dense(fconn_units, activation="relu")(x)
            x = drop(x, dropout)
    elif front == "cnn":
        for filters in (64, 128):
            x = layers.Conv1D(filters, kernel_size=5, padding="same")(x)
            if cnn_bn:
                x = layers.BatchNormalization()(x)
            x = layers.Activation("gelu")(x)
            x = layers.MaxPooling1D(pool_size=2)(x)
    else:
        raise ValueError("unknown front %r" % front)
    for _ in range(pools - 2):
        x = layers.MaxPooling1D(pool_size=2)(x)

    x = gru(True)(x)
    x = drop(x, dropout if gru1_dropout is None else gru1_dropout)
    x = gru(True)(x)
    x = drop(x, dropout)
    att = layers.MultiHeadAttention(num_heads=4, key_dim=64)(x, x)
    att = layers.LayerNormalization(epsilon=1e-6)(att)
    att = drop(att, dropout)
    x = layers.Add()([x, att])
    x = layers.LayerNormalization(epsilon=1e-6)(x)
    if n_gru == 3:
        x = gru(readout == "mean")(x)
    if readout == "mean":
        x = layers.GlobalAveragePooling1D()(x)
    return models.Model(inputs, x, name=name)


def build_cabigru_variant_autoencoder(input_shape=(500, 9), dropout_rate=0.3, lstm_hidden_units=64, ff_dim=9,
                                      decoder="cabigru", output="linear", **variant):
    """Variant encoder (inline layers) + a decoder for reconstruction pretraining.

    decoder="cabigru": the unchanged decoder of deo.models.build_autoencoder_s (linear output; with
        --output sigmoid, deo.models.build_autoencoder_legacy replaces the last layer). After each
        UpSampling it applies only per-sample layers, so its reconstruction is constant within
        blocks of 4 samples (40 ms).
    decoder="conv5bn": the same recurrent part (RepeatVector, BiGRU x2, Dropout), then
        [Conv1D k=5 (128) -> BatchNorm -> GELU -> UpSampling] and [Conv1D k=5 (64) -> BatchNorm ->
        GELU -> UpSampling], and a Conv1D k=5 output layer with activation `output` (as CNNBiGRU).

    The encoder ends in the third Bidirectional layer counted from the end, so
    deo.models.encoder_from_autoencoder extracts it without changes (requires a 3-BiGRU
    encoder with last-state readout, as in F1_F5).
    """
    if decoder not in ("cabigru", "conv5bn") or output not in ("linear", "sigmoid"):
        raise ValueError("unknown decoder %r or output %r" % (decoder, output))
    if decoder == "cabigru" and output != "linear":
        raise ValueError("the cabigru decoder gets its sigmoid from deo.models.build_autoencoder_legacy")
    encoder = build_cabigru_variant(input_shape, **variant)
    if len([l for l in encoder.layers if isinstance(l, layers.Bidirectional)]) != 3 or len(encoder.output.shape) != 2:
        raise ValueError("the pretraining path needs a 3-BiGRU encoder with last-state readout")
    encoded = layers.Dropout(dropout_rate)(encoder.output)
    d = layers.RepeatVector(input_shape[0] // 4)(encoded)
    d = layers.Bidirectional(layers.GRU(lstm_hidden_units, return_sequences=True))(d)
    d = layers.Dropout(dropout_rate)(d)
    d = layers.Bidirectional(layers.GRU(lstm_hidden_units, return_sequences=True))(d)
    d = layers.Dropout(dropout_rate)(d)
    if decoder == "cabigru":
        d = layers.Conv1D(ff_dim, kernel_size=1, padding="same")(d)
        d = layers.UpSampling1D(size=2)(d)
        d = layers.Conv1D(ff_dim, kernel_size=1, padding="same")(d)
        d = layers.UpSampling1D(size=2)(d)
        out = layers.TimeDistributed(layers.Dense(input_shape[1]))(d)
    else:
        for filters in (128, 64):
            d = layers.Conv1D(filters, kernel_size=5, padding="same")(d)
            d = layers.BatchNormalization()(d)
            d = layers.Activation("gelu")(d)
            d = layers.UpSampling1D(size=2)(d)
        out = layers.Conv1D(input_shape[1], kernel_size=5, padding="same",
                            activation="sigmoid" if output == "sigmoid" else None)(d)
    return models.Model(inputs=encoder.input, outputs=out, name="cabigru_variant_autoencoder")
