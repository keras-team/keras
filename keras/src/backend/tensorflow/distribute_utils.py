import tensorflow as tf


def num_replicas_in_sync():
    return tf.distribute.get_strategy().num_replicas_in_sync
