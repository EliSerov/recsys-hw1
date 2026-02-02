import pandas as pd
import numpy as np
from surprise import Dataset, Reader, SVD
from surprise.model_selection import train_test_split
from surprise import accuracy

class SurpriseSVDRecommender:
    def __init__(self, ratings_df):
        """
        Инициализация SVD рекомендательной системы с использованием библиотеки Surprise
        """
        self.ratings_df = ratings_df
        self.model = None
        self.trainset = None
        self.testset = None
        self.is_fitted = False
        
    def prepare_data(self, test_size=0.2):

        # Создаем Reader объект для Surprise
        reader = Reader(rating_scale=(1, 5))
        
        # Создаем Dataset объект
        data = Dataset.load_from_df(self.ratings_df[['user_id', 'book_id', 'rating']], reader)
        
        # Разделяем на train и test
        self.trainset, self.testset = train_test_split(data, test_size=test_size, random_state=42)
        
        return self
    
    def fit(self, n_factors=100, n_epochs=20, lr_all=0.005, reg_all=0.02):

        if self.trainset is None:
            self.prepare_data()
        
        # Создаем SVD модель
        self.model = SVD(n_factors=n_factors, n_epochs=n_epochs, lr_all=lr_all, reg_all=reg_all, random_state=42)
        
        # Обучаем модель
        print("Обучение SVD модели с использованием Surprise...")
        self.model.fit(self.trainset)
        self.is_fitted = True
        
        print("Обучение завершено!")
        return self
    
    def evaluate(self):

        if self.testset is None or self.model is None:
            raise ValueError("Модель не обучена или нет тестовых данных")
        
        # Предсказания на тестовой выборке
        predictions = self.model.test(self.testset)
        
        # Вычисляем RMSE
        rmse = accuracy.rmse(predictions, verbose=False)
        return rmse
    
    def predict(self, user_id, item_id):

        if not self.is_fitted:
            raise ValueError("Модель не обучена. Сначала вызовите fit()")
        
        # Предсказание
        try:
            prediction = self.model.predict(str(user_id), str(item_id))
            return prediction.est
        except:
            # Если пользователь или книга новые, возвращаем среднее значение
            return self.ratings_df['rating'].mean()
    
    def get_recommendations(self, user_id, n=5, exclude_rated=True):

        if not self.is_fitted:
            raise ValueError("Модель не обучена. Сначала вызовите fit()")

        all_items = self.ratings_df['book_id'].unique()
        
        # Если нужно исключить оцененные книги
        if exclude_rated:
            rated_items = self.ratings_df[self.ratings_df['user_id'] == user_id]['book_id'].tolist()
            items_to_predict = [str(item) for item in all_items if item not in rated_items]
        else:
            items_to_predict = [str(item) for item in all_items]
        
        # Предсказываем оценки для всех книг
        predictions = []
        for item_id in items_to_predict[:1000]:  # Ограничиваем для скорости
            try:
                prediction = self.model.predict(str(user_id), item_id)
                predictions.append((int(item_id), prediction.est))
            except:
                continue
        
        # Сортируем по убыванию предсказанных оценок
        predictions.sort(key=lambda x: x[1], reverse=True)
        
        # Берем топ-N
        top_predictions = predictions[:n]

        result_df = pd.DataFrame(top_predictions, columns=['book_id', 'predicted_rating'])
        
        return result_df
