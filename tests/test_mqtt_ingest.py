import pytest

from importlib import import_module


def test_mqtt_import_message():
    """Verify mqtt_ingest imports cleanly or raises informative ImportError when dependency missing."""
    try:
        mod = import_module('src.sensing.mqtt_ingest')
    except ImportError as e:
        # paho-mqtt not installed: message should mention how to install
        assert 'paho-mqtt' in str(e) or 'paho' in str(e)
    else:
        # Module imported: ensure MQTTSubscriber exists
        assert hasattr(mod, 'MQTTSubscriber')
