# Web Scraping for Machine Learning

[![Oxylabs promo code](https://raw.githubusercontent.com/oxylabs/product-integrations/refs/heads/master/Affiliate-Universal-1090x275.png)](https://oxylabs.io/pages/gitoxy?utm_source=github&utm_medium=referral&utm_content=web-scraping-machine-learning&utm_campaign=banner&groupid=877)

<p align="left">
  <a href="https://oxylabs.io/?utm_source=github&utm_medium=referral&utm_content=web-scraping-machine-learning&utm_campaign=banner&groupid=877"><img src="https://img.shields.io/badge/%F0%9F%9A%80_Get_Started-FF6B35?style=for-the-badge" alt="Get started"></a>
  <a href="https://developers.oxylabs.io/products/web-api?utm_source=github&utm_medium=referral&utm_content=web-scraping-machine-learning&utm_campaign=banner&groupid=877"><img src="https://img.shields.io/badge/%F0%9F%93%9A_Documentation-4A90E2?style=for-the-badge" alt="Documentation"></a>
  <a href="https://dashboard.oxylabs.io/?utm_source=github&utm_medium=referral&utm_content=web-scraping-machine-learning&utm_campaign=banner&groupid=877"><img src="https://img.shields.io/badge/%F0%9F%93%8A_Dashboard-2EA44F?style=for-the-badge" alt="Dashboard"></a>
  <a href="https://discord.gg/Pds3gBmKMH"><img src="https://img.shields.io/badge/%F0%9F%92%AC_Discord-5865F2?style=for-the-badge" alt="Discord"></a>
  <a href="https://www.youtube.com/@oxylabs"><img src="https://img.shields.io/badge/%E2%96%B6%EF%B8%8F_YouTube-FF0000?style=for-the-badge" alt="YouTube"></a>
</p>

You can see the full guide on our [blog](https://oxylabs.io/blog/web-scraping-for-machine-learning?utm_source=github&utm_medium=referral&utm_content=web-scraping-machine-learning&groupid=877).

- [What is web scraping for machine learning?](#what-is-web-scraping-for-machine-learning)
- [Practical use cases](#practical-use-cases)
- [Why choose Oxylabs?](#why-choose-oxylabs)
- [FAQ](#faq)
- [Learn more](#learn-more)
- [Contacts](#contacts)

## What is web scraping for machine learning?

Every model starts with a dataset, and public web pages are one of the few sources large and
current enough to build one from. Web scraping for machine learning is simply that first step:
collecting the raw observations, then reshaping them into the table a model can be trained on.

The collection and the modelling are rarely the hard parts. What sits between them is: pages
change shape, numbers arrive as strings with currency symbols, rows go missing, and a model trained
on dirty input will happily learn the dirt. This tutorial walks the whole path on one example —
scraping historical price data, cleaning it in pandas, visualising it, preparing features, and
training a model that predicts the next value.

## Project requirements

```bash
$ python3 -m pip install requests_html beautifulsoup4
```

```bash
$ python3 -m pip install pandas numpy matplotlib seaborn tensorflow scikit-learn keras
```

## Extracting the data

If we’re looking at machine learning projects, Jupyter Notebook is a great choice as it’s easier to run and rerun a few lines of code. Moreover, the plots are in the same Notebook.

Begin with importing required libraries as follows:

```python
from requests_html import HTMLSession
import pandas as pd
```

For web scraping, we only need `Requests-HTML`. The primary reason is that `Requests-HTML` is a powerful library that can handle all our web scraping tasks, such as extracting the HTML code from websites and parsing this code into Python objects. Further benefits come from the library’s ability to function as an HTML parser, meaning collecting data and labeling can be performed using the same library. 

Next, we use Pandas for loading the data in a DataFrame for further processing.

In the next cell, create a session and get the response from your target URL.

```python
url = 'https://finance.yahoo.com/quote/AAPL/history?p=AAPL&guccounter=1&period1=1556113078&period2=1713965616'
session = HTMLSession()
r = session.get(url)
```

After this, use XPath to select the desired data. It’ll be easier if each row is represented as a dictionary where the key is the column name. All these dictionaries can then be added to a list.

```python
rows = r.html.xpath('//table/tbody/tr')
symbol = 'AAPL'
data = []
for row in rows:
    if len(row.xpath('.//td')) < 7:
        continue
    data.append({
        'Symbol':symbol,
        'Date':row.xpath('.//td[1]/text()')[0],
        'Open':row.xpath('.//td[2]/text()')[0],
        'High':row.xpath('.//td[3]/text()')[0],
        'Low':row.xpath('.//td[4]/text()')[0],
        'Close':row.xpath('.//td[5]/text()')[0],
        'Adj Close':row.xpath('.//td[6]/text()')[0],
        'Volume':row.xpath('.//td[7]/text()')[0]
    }) 
df = pd.DataFrame(data)
```

The results of web scraping are being stored in the variable data. To understand why such actions are taken, we must consider that these variables are a list of dictionaries that can be easily converted to a data frame. Furthermore, completing the steps mentioned above will also help to complete the vital step of data labeling.

![](https://images.prismic.io/oxylabs-sm/OGFjNzk2M2YtN2FlOS00YWY2LWFiMzEtOTM2YTBkMGZjYmM5_initial_dataframe.png?auto=compress,format&rect=0,0,2237,498&w=2237&h=498&fm=webp&dpr=2&q=50)

The provided example’s data frame is not yet ready for the machine learning step. It still needs additional cleaning.

## Cleaning the data

Now that the data has been collected using web scraping, we need to clean it up. The primary reason for this action is uncertainty whether the data frame is acceptable; therefore, it’s recommended to verify everything by running `df.info()`.

![](https://images.prismic.io/oxylabs-sm/NmZiMzFkNjctYmE2MS00YTc5LWE3ZTQtOWU5YzBmNTZkZWZj_df_info.png?auto=compress,format&rect=0,0,2240,649&w=2240&h=649&fm=webp&dpr=2&q=50)

As evident from the above screen-print, all the columns have data type as object. For machine learning algorithms, these should be numbers.

Dates can be handled using `Pandas.to_datetime`. It’ll take a series and convert the values to `datetime`. This can then be used as follows:

```python
df['Date'] = pd.to_datetime(df['Date'])
```

The issue we ran into now is that the other columns were not automatically converted to numbers because of comma separators. 

Thankfully, there are multiple ways to handle this. The easiest one is to remove the comma by calling `str.replace()` function. The astype function can also be called in the same line which will then return a `float`.

```python
str_cols = ['High', 'Low', 'Close', 'Adj Close', 'Volume']
df[str_cols]=df[str_cols].replace(',', '', regex=True).astype(float)
```

Finally, if there are any `None` or `NaN` values, these can be deleted by calling the `dropna()`.

```python
df.dropna(inplace=True)
```

As the last step, set the `Date` column as the index and preview the data frame.

```python
df = df.set_index('Date')
df.head()
```

![](https://images.prismic.io/oxylabs-sm/ZmY1ODUxYzUtZGY0Yy00M2M0LWIzNzUtODhkYjBhYjQwMWJl_clean_dataframe.png?auto=compress,format&rect=0,0,2242,541&w=2242&h=541&fm=webp&dpr=2&q=50)

The data frame is now clean and ready to be sent to the machine learning model.

## Visualizing the data

Before we begin the section on machine learning, let’s have a quick look at the closing price trend.

First, import the packages and set the plot styles:

```python
import matplotlib.pyplot as plt
import seaborn as sns
sns.set_style('darkgrid')
plt.style.use('ggplot')
```

Next, enter the following lines to plot the `Adj Close`, which is the adjusted closing price

```python
plt.figure(figsize=(15, 6))
df['Adj Close'].plot()
plt.ylabel('Adj Close')
plt.xlabel(None)
plt.title('Closing Price of AAPL')
plt.show()
```

![](https://images.prismic.io/oxylabs-sm/NTA2ZGQxZmUtNWZkMi00ODQzLTljMTAtMGUyNTEyZGJiZGZj_closing_price_aapl.png?auto=compress,format&rect=0,0,889,351&w=889&h=351&fm=webp&dpr=2&q=50)

## Preparing data for machine learning

The first step to machine learning is the selection of features and values we want to predict. 

In this example, the “Adjusted Close” is dependent on the “Close” part. Therefore, we’ll ignore the `Close` column and focus on `Adj Close`.

The features are usually stored in a variable named `X` and the values that we want to predict are stored in a variable `y`.

```python
features = ['Open', 'High', 'Low', 'Volume']
y = df.filter(['Adj Close'])
```

The next step we have to consider is feature scaling. It’s used to normalize the features, i.e., the independent variables. Within our example, we can use `MinMaxScaler`. This class is part of the preprocessing module of the Sci Kit Learn library.

First, we’ll create an object of this class. Then, we’ll train and transform the values using the `fit_transform` method as follows:

```python
from sklearn.preprocessing import MinMaxScaler
scaler = MinMaxScaler()
X = scaler.fit_transform(df[features])
```

The next step is splitting the data we have received into two datasets, test and training.

The example we’re working with today is a time-series data, meaning data that changes over a time period requires specialized handling. The `TimeSeriesSplit` function from SKLearn’s `model_selection` module will be what we need here.

```python
from sklearn.model_selection import TimeSeriesSplit
tscv = TimeSeriesSplit(n_splits=10) 
for train_index, test_index in tscv.split(X):
    X_train, X_test = X[train_index], X[test_index]
     y_train, y_test = y.iloc[train_index], y.iloc[test_index]
```

Our approach for today will be creating a neural network that uses an LSTM or a Long Short-Term Memory layer. LSTM expects a 3-dimensional input with information about the batch size, timesteps, and input dimensions. We need to reshape the features as follows:

```python
X_train = X_train.reshape(X_train.shape[0], 1, X_train.shape[1])
X_test = X_test.reshape(X_test.shape[0], 1, X_test.shape[1])
```

## Training the model and predictions
We’re now ready to create a model. Import the `Sequential` model, `LSTM` layer, and `Dense` layer from Keras as follows:

```python
from keras.models import Sequential
from keras.layers import LSTM, Dense
```

Continue by creating an instance of the Sequential model and adding two layers. The first layer will be an LSTM with 32 units while the second will be a Dense layer.

```python
model = Sequential()
model.add(LSTM(32, activation='relu', return_sequences=False))
model.add(Dense(1))
model.compile(loss='mean_squared_error', optimizer='adam')
```

The model can be trained with the following line of code:

```python
model.fit(X_train, y_train, epochs=100, batch_size=8)
```

While the predictions can be made using this line of code:

```python
y_pred= model.predict(X_test)
```

Finally, let’s plot the actual values and predicted values with the following:

```python
plt.figure(figsize=(15, 6))
plt.plot(y_test.values, label='Actual Value')
plt.plot(y_pred, label='Predicted Value')
plt.ylabel('Adjusted Close (Scaled)')
plt.xlabel('Time Scale')
plt.legend()
```

![](https://images.prismic.io/oxylabs-sm/NTE5ZGFkMDUtN2U4Ni00ZmZjLTkwNDEtNjYxYzZmY2NkZjhl_predictions.png?auto=compress,format&rect=0,0,889,370&w=889&h=370&fm=webp&dpr=2&q=50)

## Practical use cases

| Use case | What it shows |
| --- | --- |
| Collecting a dataset | Historical stock pages fetched and turned into rows with Requests-HTML |
| Cleaning | Types fixed, missing values handled and columns renamed in pandas |
| Exploration | Matplotlib and Seaborn plots used to see the shape of the data before modelling |
| Feature preparation | Scaling and the train/test split that keeps evaluation honest |
| Training | A Keras model fitted on the prepared dataset |
| Prediction | Model output compared against the held-back data |

## Why choose Oxylabs?

- **Access handled for you:** JavaScript rendering, proxy rotation and traffic challenges are the service's problem, not your code's.
- **Built for scale:** the same infrastructure behind millions of daily requests, with a 195+ country proxy pool underneath.
- **Output you can use:** Markdown, HTML, structured JSON or a screenshot, chosen per request.
- **Pay for results, not attempts:** you are charged for successfully delivered results — see [pricing](https://oxylabs.io/products/web-api/scrape/pricing?utm_source=github&utm_medium=referral&utm_content=web-scraping-machine-learning&groupid=877).
- **Support around the clock:** 24/7 support, trusted by 15,000+ clients globally.

To evaluate our products before purchasing, you may request a free trial by submitting an inquiry. Free trials are subject to approval and involve no upfront commitment.

## FAQ

### How much data do I need before training a model?

It depends far more on the problem than on a number. A simple regression over a clean, well-chosen feature set can work with hundreds of rows; a neural network with many parameters needs orders of magnitude more before it generalises. Start small, measure on held-back data, and collect more only when the error says you should.

### Why clean the data before modelling?

Because models cannot tell noise from signal. A price column stored as text, a date in two formats, or a handful of missing rows will each change what the model learns. The cleaning section above is short, but it is what makes the training section meaningful.

### Can I scrape the data continuously to retrain the model?

Yes, and for anything price- or demand-related you should — a model trained once drifts as the world moves. Schedule the collection step and keep each run's output, so retraining is a matter of pointing at a longer history. [Web API](https://oxylabs.io/products/web-api?utm_source=github&utm_medium=referral&utm_content=web-scraping-machine-learning&groupid=877) is built for that kind of repeated, unattended collection.

### What libraries does this tutorial use?

Requests-HTML and Beautiful Soup for collection, pandas and NumPy for the dataframe work, Matplotlib and Seaborn for the plots, and scikit-learn with TensorFlow and Keras for the model. Jupyter Notebook is recommended, since the plots then live beside the code.

### Is the data I scrape fit to train on?

Check two things before you rely on it: that the pages are public and that the values mean what you think they mean. A column that silently changes units or timezone partway through the history will teach the model something false, and that is far harder to spot later than at collection time.

## Learn more

- [Web API](https://oxylabs.io/products/web-api?utm_source=github&utm_medium=referral&utm_content=web-scraping-machine-learning&groupid=877) — managed fetching, rendering and parsing, and its [documentation](https://developers.oxylabs.io/products/web-api?utm_source=github&utm_medium=referral&utm_content=web-scraping-machine-learning&groupid=877)
- [Web scraping for machine learning](https://oxylabs.io/blog/web-scraping-for-machine-learning?utm_source=github&utm_medium=referral&utm_content=web-scraping-machine-learning&groupid=877) — the full write-up
- [Python web scraping](https://oxylabs.io/blog/python-web-scraping?utm_source=github&utm_medium=referral&utm_content=web-scraping-machine-learning&groupid=877) and [Beautiful Soup parsing](https://github.com/oxylabs/beautiful-soup-parsing-tutorial)
- [Pricing](https://oxylabs.io/products/web-api/scrape/pricing?utm_source=github&utm_medium=referral&utm_content=web-scraping-machine-learning&groupid=877)
- [Web scraping tutorials](https://github.com/oxylabs/web-scraping-tutorials) — the full index of Oxylabs tutorial repositories

## Contacts

If you have questions or need support, reach out at [support@oxylabs.io](mailto:support@oxylabs.io), through live chat on the [Oxylabs Dashboard](https://dashboard.oxylabs.io/?utm_source=github&utm_medium=referral&utm_content=web-scraping-machine-learning&groupid=877), or join our [Discord community](https://discord.gg/Pds3gBmKMH). You can also watch on [YouTube](https://www.youtube.com/@oxylabs) and follow Oxylabs on [GitHub](https://github.com/oxylabs). For enterprise inquiries, contact your dedicated account manager.
