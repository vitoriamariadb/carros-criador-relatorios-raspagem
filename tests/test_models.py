"""
Testes para módulos de ML.
"""
import pytest
import pandas as pd
import numpy as np
from src.data.cleaner import DataCleaner
from src.data.feature_engineering import FeatureEngineer
from src.models.price_predictor import PricePredictor


class TestDataCleaner:
    """Testes para DataCleaner."""

    def setup_method(self):
        """Setup executado antes de cada teste."""
        self.cleaner = DataCleaner()

    def test_clean_text(self):
        """Testa limpeza de texto."""
        assert self.cleaner._clean_text('  texto  com  espaços  ') == 'Texto Com Espaços'
        assert self.cleaner._clean_text('MAIÚSCULAS') == 'Maiúsculas'
        assert self.cleaner._clean_text(None) is None
        assert self.cleaner._clean_text('') is None

    def test_clean_price(self):
        """Testa limpeza de preço."""
        assert self.cleaner._clean_price('R$ 45.000,00') == 45000.0
        assert self.cleaner._clean_price(35000) == 35000.0
        assert self.cleaner._clean_price('25000') == 25000.0
        assert self.cleaner._clean_price(None) is None

        # Valores fora do range válido
        assert self.cleaner._clean_price(1000) is None
        assert self.cleaner._clean_price(2000000) is None

    def test_clean_year(self):
        """Testa limpeza de ano."""
        assert self.cleaner._clean_year(2020) == 2020
        assert self.cleaner._clean_year('2019') == 2019
        assert self.cleaner._clean_year('Ano: 2018') == 2018
        assert self.cleaner._clean_year(None) is None

        # Anos fora do range válido
        assert self.cleaner._clean_year(1980) is None
        assert self.cleaner._clean_year(2030) is None

    def test_clean_km(self):
        """Testa limpeza de quilometragem."""
        assert self.cleaner._clean_km('50.000 km') == 50000
        assert self.cleaner._clean_km(75000) == 75000
        assert self.cleaner._clean_km('120000') == 120000
        assert self.cleaner._clean_km(None) is None

        # Valores fora do range válido
        assert self.cleaner._clean_km(600000) is None

    def test_clean_fuel(self):
        """Testa padronização de combustível."""
        assert self.cleaner._clean_fuel('gasolina') == 'Gasolina'
        assert self.cleaner._clean_fuel('FLEX') == 'Flex'
        assert self.cleaner._clean_fuel('etanol') == 'Álcool'
        assert self.cleaner._clean_fuel('Diesel') == 'Diesel'
        assert self.cleaner._clean_fuel(None) is None
        assert self.cleaner._clean_fuel('desconhecido') is None

    def test_clean_transmission(self):
        """Testa padronização de câmbio."""
        assert self.cleaner._clean_transmission('manual') == 'Manual'
        assert self.cleaner._clean_transmission('AUTOMÁTICO') == 'Automático'
        assert self.cleaner._clean_transmission('CVT') == 'Automático'
        assert self.cleaner._clean_transmission(None) is None

    def test_clean_dataframe(self):
        """Testa limpeza completa de DataFrame."""
        data = {
            'titulo': ['Toyota Corolla', 'Honda Civic', 'Volkswagen Gol'],
            'preco': [85000, 95000, 35000],
            'ano': [2020, 2019, 2018],
            'km': [20000, 35000, 60000],
            'combustivel': ['flex', 'gasolina', 'flex'],
            'cambio': ['automatico', 'manual', 'manual'],
            'cor': ['Prata', 'Preto', 'Branco']
        }
        df = pd.DataFrame(data)

        df_clean = self.cleaner.clean_dataframe(df)

        assert len(df_clean) == 3
        assert 'idade' in df_clean.columns
        assert 'categoria_preco' in df_clean.columns
        assert df_clean['combustivel'].iloc[0] == 'Flex'


class TestFeatureEngineer:
    """Testes para FeatureEngineer."""

    def setup_method(self):
        """Setup executado antes de cada teste."""
        self.engineer = FeatureEngineer()

    def test_create_features(self):
        """Testa criação de features."""
        data = {
            'titulo': ['Carro 1', 'Carro 2'],
            'preco': [50000, 80000],
            'ano': [2018, 2020],
            'km': [60000, 30000],
            'combustivel': ['Flex', 'Gasolina'],
            'cambio': ['Manual', 'Automático'],
            'marca': ['Toyota', 'Honda'],
            'idade': [3, 1]
        }
        df = pd.DataFrame(data)

        df_features = self.engineer.create_features(df)

        assert 'km_por_ano' in df_features.columns
        assert 'log_preco' in df_features.columns
        assert 'log_km' in df_features.columns
        assert 'is_novo' in df_features.columns
        assert 'is_flex' in df_features.columns

    def test_encode_categorical(self):
        """Testa codificação de variáveis categóricas."""
        data = {
            'marca': ['Toyota', 'Honda', 'Toyota', 'Volkswagen'],
            'combustivel': ['Flex', 'Gasolina', 'Flex', 'Diesel']
        }
        df = pd.DataFrame(data)

        df_encoded = self.engineer.encode_categorical(
            df,
            ['marca', 'combustivel'],
            fit=True
        )

        assert 'marca_encoded' in df_encoded.columns
        assert 'combustivel_encoded' in df_encoded.columns

    def test_create_dummies(self):
        """Testa criação de variáveis dummy."""
        data = {
            'combustivel': ['Flex', 'Gasolina', 'Flex', 'Diesel'],
            'cambio': ['Manual', 'Automático', 'Manual', 'Manual']
        }
        df = pd.DataFrame(data)

        df_dummies = self.engineer.create_dummies(df, ['combustivel'])

        # Verifica se colunas dummy foram criadas
        dummy_cols = [col for col in df_dummies.columns if col.startswith('combustivel_')]
        assert len(dummy_cols) > 0


class TestPricePredictor:
    """Testes para PricePredictor."""

    def setup_method(self):
        """Setup executado antes de cada teste."""
        self.predictor = PricePredictor('random_forest')

    def test_model_initialization(self):
        """Testa inicialização do modelo."""
        assert self.predictor is not None
        assert self.predictor.model_type == 'random_forest'
        assert self.predictor.is_trained is False

    def test_train_predict(self):
        """Testa treino e predição."""
        # Cria dataset sintético
        np.random.seed(42)
        n_samples = 200

        X = pd.DataFrame({
            'ano': np.random.randint(2010, 2021, n_samples),
            'km': np.random.randint(10000, 150000, n_samples),
            'idade': np.random.randint(1, 10, n_samples),
            'is_flex': np.random.randint(0, 2, n_samples),
            'is_automatico': np.random.randint(0, 2, n_samples)
        })

        # Target com alguma correlação
        y = 50000 - (X['idade'] * 3000) + (X['is_automatico'] * 5000) + np.random.randn(n_samples) * 5000

        # Treina
        metrics = self.predictor.train(X, y, test_size=0.3)

        assert self.predictor.is_trained is True
        assert 'test_r2' in metrics
        assert 'test_rmse' in metrics
        assert metrics['test_r2'] >= 0

        # Prediz
        predictions = self.predictor.predict(X.head(10))
        assert len(predictions) == 10
        assert all(isinstance(p, (int, float)) for p in predictions)

    def test_predict_single(self):
        """Testa predição de amostra única."""
        # Treina com dataset mínimo
        np.random.seed(42)
        X = pd.DataFrame({
            'feature1': np.random.rand(100),
            'feature2': np.random.rand(100)
        })
        y = X['feature1'] * 2 + X['feature2'] * 3 + np.random.randn(100) * 0.1

        self.predictor.train(X, y)

        # Prediz amostra única
        sample = {'feature1': 0.5, 'feature2': 0.8}
        prediction = self.predictor.predict_single(sample)

        assert isinstance(prediction, float)

    def test_feature_importance(self):
        """Testa extração de importância de features."""
        np.random.seed(42)
        X = pd.DataFrame({
            'important': np.random.rand(100) * 100,
            'noise': np.random.rand(100)
        })
        y = X['important'] * 2 + np.random.randn(100) * 0.1

        self.predictor.train(X, y)

        importance = self.predictor.get_feature_importance(top_n=2)

        assert len(importance) == 2
        assert 'feature' in importance.columns
        assert 'importance' in importance.columns


# "A qualidade nunca é um acidente; é sempre o resultado de um esforço inteligente." - John Ruskin

