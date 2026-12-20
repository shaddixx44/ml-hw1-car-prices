from pathlib import Path
import pickle

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent


@st.cache_resource
def load_model():
    with (ROOT / 'car_model.pickle').open('rb') as file:
        return pickle.load(file)


@st.cache_data
def load_eda():
    return pd.read_csv(ROOT / 'data/cars_eda.csv')


def prepare_features(data, bundle):
    features = bundle['features']
    missing = [c for c in features if c not in data.columns]
    if missing:
        raise ValueError('Не хватает столбцов: ' + ', '.join(missing))

    data = data[features].copy()
    numeric = bundle['numeric_features'] + ['seats']
    for col in numeric:
        values = data[col].astype('string').str.strip()
        if col in ['mileage', 'engine', 'max_power']:
            values = values.str.split().str[0]
        data[col] = pd.to_numeric(values, errors='coerce').replace(
            [np.inf, -np.inf], np.nan
        )
        if col in bundle['medians']:
            data[col] = data[col].fillna(bundle['medians'][col])
        if data[col].isna().any():
            raise ValueError(f'В столбце {col} есть некорректные значения')

    for col in bundle['categorical_features']:
        if col != 'seats':
            data[col] = data[col].astype('string').str.strip()
            if data[col].isna().any() or data[col].eq('').any():
                raise ValueError(f'В столбце {col} есть пустые значения')
    for col in ['engine', 'seats']:
        data[col] = data[col].astype(int)
    return data


def predict(data, bundle):
    return bundle['pipeline'].predict(prepare_features(data, bundle))


def main():
    st.set_page_config(page_title='Прогноз стоимости авто', layout='wide')
    bundle = load_model()
    eda = load_eda()
    metrics = pd.read_csv(ROOT / 'metrics.csv', index_col='model')
    ridge = metrics.loc['Ridge + Cat (GridSearch)']

    st.title('Прогноз стоимости автомобиля')
    st.caption('Ridge-регрессия с числовыми и категориальными признаками')
    c1, c2, c3 = st.columns(3)
    c1.metric('Обучающая выборка', f'{len(eda):,}'.replace(',', ' '))
    c2.metric('R² на тесте', f"{ridge['R2_test']:.3f}")
    c3.metric('Прогнозы с ошибкой ≤ 10%', f"{ridge['business_metric']:.1%}")

    forecast_tab, eda_tab, coef_tab = st.tabs(
        ['Прогноз цены', 'Анализ данных', 'Коэффициенты модели']
    )

    with forecast_tab:
        method = st.radio('Способ ввода', ['Один автомобиль', 'Загрузка CSV'],
                          horizontal=True)
        if method == 'Один автомобиль':
            with st.form('car'):
                left, right = st.columns(2)
                with left:
                    year = st.number_input('Год выпуска', 1980, 2030, 2015)
                    km = st.number_input('Пробег, км', min_value=0, value=80000)
                    mileage = st.number_input('Пробег на единицу топлива (mileage)',
                                              min_value=0.0, value=20.0)
                    engine = st.number_input('Объём двигателя, см³', min_value=1, value=1200)
                    power = st.number_input('Мощность, bhp', min_value=0.0, value=80.0)
                with right:
                    cats = bundle['categories']
                    fuel = st.selectbox('Топливо', sorted(cats['fuel']))
                    transmission = st.selectbox('Коробка передач', sorted(cats['transmission']))
                    seller = st.selectbox('Тип продавца', sorted(cats['seller_type']))
                    owner = st.selectbox('Количество владельцев', cats['owner'])
                    seats = st.selectbox('Число мест', sorted(cats['seats']),
                                         index=sorted(cats['seats']).index(5))
                submitted = st.form_submit_button('Рассчитать цену', type='primary')
            if submitted:
                row = pd.DataFrame([{
                    'year': year, 'km_driven': km, 'mileage': mileage,
                    'engine': engine, 'max_power': power, 'seats': seats,
                    'fuel': fuel, 'transmission': transmission,
                    'seller_type': seller, 'owner': owner,
                }])
                value = predict(row, bundle)[0]
                st.metric('Прогнозируемая стоимость', f'{value:,.0f}'.replace(',', ' '))
                if value < 0:
                    st.warning('Модель дала отрицательную цену. Проверьте введённые параметры.')
                st.caption('Цена выражена в единицах selling_price исходного набора данных.')
        else:
            example = eda[bundle['features']].head(3).to_csv(index=False).encode('utf-8')
            st.download_button('Скачать пример CSV', example, 'cars_example.csv', 'text/csv')
            file = st.file_uploader('CSV с признаками автомобилей', type=['csv'])
            if file is not None:
                try:
                    data = pd.read_csv(file)
                    if data.empty:
                        raise ValueError('В CSV нет строк с данными')
                    prepared = prepare_features(data, bundle)
                    unknown = [
                        col for col in bundle['categorical_features']
                        if not prepared[col].isin(bundle['categories'][col]).all()
                    ]
                    if unknown:
                        st.warning('Встречены новые категории: ' + ', '.join(unknown))
                    result = data.copy()
                    result['predicted_price'] = bundle['pipeline'].predict(prepared).round(2)
                    st.dataframe(result, hide_index=True)
                    st.download_button('Скачать прогнозы', result.to_csv(index=False).encode('utf-8'),
                                       'predictions.csv', 'text/csv')
                except (ValueError, KeyError, pd.errors.ParserError) as error:
                    st.error(str(error))

    with eda_tab:
        st.subheader('Распределение цен и связь с мощностью')
        left, right = st.columns(2)
        with left:
            fig, ax = plt.subplots(figsize=(6, 4))
            ax.hist(eda['selling_price'], bins=45, color='#387A90')
            ax.set(xlabel='Стоимость', ylabel='Число автомобилей')
            st.pyplot(fig)
            plt.close(fig)
        with right:
            fig, ax = plt.subplots(figsize=(6, 4))
            ax.scatter(eda['max_power'], eda['selling_price'], alpha=.3, s=12, color='#387A90')
            ax.set(xlabel='Мощность, bhp', ylabel='Стоимость')
            st.pyplot(fig)
            plt.close(fig)
        category = st.selectbox('Сравнить среднюю цену по', ['fuel', 'transmission', 'seller_type', 'owner'])
        st.bar_chart(eda.groupby(category)['selling_price'].mean().sort_values())
        st.caption('Графики построены по тренировочной выборке после обработки пропусков и дубликатов.')

    with coef_tab:
        st.subheader('Коэффициенты Ridge на стандартизованных признаках')
        coefs = pd.DataFrame({
            'Признак': bundle['feature_names'],
            'Коэффициент': bundle['pipeline'].named_steps['model'].coef_
        })
        coefs = coefs.sort_values('Коэффициент')
        fig, ax = plt.subplots(figsize=(9, max(5, len(coefs) * .28)))
        ax.barh(coefs['Признак'], coefs['Коэффициент'],
                color=np.where(coefs['Коэффициент'] >= 0, '#387A90', '#BD6C54'))
        ax.axvline(0, color='gray', linewidth=.8)
        ax.set_xlabel('Коэффициент')
        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)
        st.caption('Знак показывает направление связи в модели при прочих равных. '
                   'Для категорий сравнение идёт с отброшенной базовой категорией.')
        st.dataframe(metrics.style.format({'R2_train': '{:.3f}', 'R2_test': '{:.3f}',
                                            'MSE_train': '{:.3e}', 'MSE_test': '{:.3e}',
                                            'business_metric': '{:.2%}'}))


if __name__ == '__main__':
    main()
