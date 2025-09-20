
from app.model import train_model

def test_training():
    model, X_test, y_test = train_model()
    assert model is not None
    assert len(X_test) > 0
