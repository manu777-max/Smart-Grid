"""Grid Assistant: a small chatbot for the Smart Grid dashboard.

How it works (explainable AI, no internet or API key needed):
  1. INTENT CLASSIFICATION: the question is turned into TF-IDF vectors and compared (cosine similarity)
     with example questions for each intent, so differently worded questions reach the same intent.
  2. GROUNDED ANSWERS: the answer is computed from the project itself (the 7-day forecast, the alert rules,
     the model metrics) or taken from a small knowledge base about the project.
Quick test:  python chatbot.py
"""
import re
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from multiday import forecast, daily_summary

EXAMPLES = {
    "forecast": ["what is the forecast for tomorrow", "forecast for the next 3 days", "predict next week demand", "how much electricity will be used tomorrow",
                 "show me the forecast", "what will the demand be on monday", "demand for the coming days", "give me the next 5 days forecast"],
    "peak_time": ["when is the peak demand", "at what hour is demand highest tomorrow", "what time is the peak", "peak hour tomorrow", "which hour has maximum load"],
    "highest_day": ["which day has the highest demand", "busiest day this week", "which day will have maximum load", "highest demand day"],
    "alerts": ["are there any peak alerts", "is there a peak alert this week", "any warning days coming", "will there be a high demand day", "show me alerts"],
    "advice": ["what should i do", "what action should we take", "should i reduce load", "give me a recommendation", "what is the recommendation for tomorrow", "do i need to shift load", "advice for the operator"],
    "accuracy": ["how accurate is the model", "what is the accuracy", "how good is the prediction", "how reliable is the forecast", "model performance", "how well does it work"],
    "r2": ["what is r2", "explain r squared", "what does r2 mean", "r2 score meaning"],
    "mae": ["what is mae", "mean absolute error meaning", "explain mae"],
    "rmse": ["what is rmse", "root mean square error meaning", "explain rmse"],
    "mape": ["what is mape", "percentage error meaning", "explain mape"],
    "peak_def": ["what is a peak alert", "what does peak alert mean", "define high demand alert", "when do you raise a peak alert"],
    "warning_def": ["what is a warning", "what does warning day mean", "difference between warning and peak", "what is normal status", "what does no action mean"],
    "threshold": ["what is the peak threshold", "how is the threshold decided", "what is the 85th percentile", "what do the sliders do", "what is the percentile threshold"],
    "naive": ["what is the naive baseline", "what is baseline model", "why do you compare with naive", "what is the benchmark"],
    "how_predict": ["how does it predict", "how does the model forecast the future", "how does the prediction work", "explain how forecasting works", "how do you predict demand", "how does it predict the future", "how does it forecast the future"],
    "data_used": ["which dataset is used", "where is the data from", "what data do you use", "data source", "which data was used for prediction"],
    "dataset_size": ["how big is the dataset", "how many records", "dataset size", "how many rows of data", "how many hours of data"],
    "models": ["which models are used", "what algorithms do you use", "why random forest", "what is gradient boosting", "which machine learning models"],
    "features": ["what features are used", "how many features", "which columns are used for prediction", "what are the inputs to the model", "which column is predicted"],
    "limits": ["what are the limitations", "what can go wrong", "what are the drawbacks", "weaknesses of the model", "what is the future scope"],
    "weather": ["does it use weather", "what about temperature", "do you consider holidays", "what about festivals and holidays"],
    "range": ["what is the shaded band", "what is the 80 percent range", "what is the uncertainty range", "confidence interval meaning"],
    "horizon": ["how many days ahead can it forecast", "how far can you predict", "can it predict next month", "forecast horizon", "how far into the future can you see"],
    "best_model": ["which model is best", "which model performs best", "best algorithm", "which model is better", "random forest or boosting which is better"],
    "greeting": ["hello", "hi there", "hey", "good morning", "good evening"],
    "help": ["help", "what can you do", "what can i ask", "how to use this assistant", "list of questions"],
    "thanks": ["thanks", "thank you", "ok thanks", "great thank you"],
}
STOP = {"the", "is", "a", "an", "of", "to", "for", "it", "what", "are", "does", "do", "i", "in", "on", "me", "you", "be", "there", "this", "that", "and", "we", "can", "my", "our", "with", "at", "by"}
_DAYS = {"monday": 0, "tuesday": 1, "wednesday": 2, "thursday": 3, "friday": 4, "saturday": 5, "sunday": 6}
_STATUS_TEXT = {"HIGH-DEMAND DAY": "high-demand day", "WARNING DAY": "warning day", "NORMAL": "normal day"}


class GridAssistant:
    def __init__(self, s, r24, r168, models, metrics, naive_metrics, model_name, dataset_name):
        self.m, self.metrics, self.naive, self.model_name, self.dataset = models, metrics, naive_metrics, model_name, dataset_name
        self.last = s.dropna().index[-1]; self.first = s.dropna().index[0]; self.n_hours = int(s.notna().sum())
        fc = forecast(models, s, r24, r168, self.last, 7)
        cnt = fc.groupby(fc.index.normalize()).size()
        self.fc = fc[fc.index.normalize().isin(cnt[cnt == 24].index)]        # complete days only
        self.ds = daily_summary(self.fc, models["thr"]); self.ds["Date"] = pd.to_datetime(self.ds["Date"])
        self.labels, self.texts = [], []
        for k, v in EXAMPLES.items():
            for t in v: self.labels.append(k); self.texts.append(t)
        self.vec = TfidfVectorizer(ngram_range=(1, 2), stop_words=sorted(STOP)).fit(self.texts); self.mat = self.vec.transform(self.texts)

    # ---------- intent classification ----------
    def intent(self, text):
        sims = cosine_similarity(self.vec.transform([text.lower()]), self.mat)[0]
        i = int(sims.argmax()); return self.labels[i], float(sims[i])

    # ---------- helpers ----------
    def _fmt(self, r):
        d = pd.Timestamp(r.Date); st = _STATUS_TEXT[r.Status]
        act = "no action needed" if r.Status == "NORMAL" else r.Recommendation[0].lower() + r.Recommendation[1:]
        return f"- **{d:%a %d %b}**: peak about {r.Peak_MW:,.0f} MW around {r.Peak_Hour}:00, average {r.Mean_MW:,.0f} MW. {st.capitalize()}; {act}."

    def _select(self, text):
        t = text.lower(); n = len(self.ds)
        for name, wd in _DAYS.items():
            if name in t: return self.ds[self.ds.Date.dt.weekday == wd], f"for {name.capitalize()}"
        if "day after tomorrow" in t: return self.ds.iloc[1:2], "for the day after tomorrow"
        if "tomorrow" in t: return self.ds.iloc[0:1], "for tomorrow"
        m = re.search(r"(\d+)\s*-?\s*day", t)
        if m:
            want = int(m.group(1)); k = max(1, min(want, n))
            note = f" (I can forecast up to {n} complete days)" if want > n else ""
            return self.ds.iloc[:k], f"for the next {k} days{note}"
        if "week" in t: return self.ds, f"for the next {n} days"
        return self.ds.iloc[:3], "for the next 3 days"

    def _base(self):
        return f"Based on data up to **{self.last:%d %b %Y %H:%M}** in {self.dataset}"

    # ---------- answers ----------
    def reply(self, text):
        text = text.strip()
        if not text: return "Please type a question. Type **help** to see what you can ask."
        label, score = self.intent(text)
        if score < 0.25:
            return ("I did not understand that. I can answer questions about the **forecast** (for example, *forecast for the next 3 days*), "
                    "**alerts and advice**, **how accurate the model is**, and **how the project works**. Type **help** for examples.")
        return getattr(self, "_" + label)(text)

    def _forecast(self, text):
        rows, what = self._select(text)
        if rows.empty: return f"That day is outside the forecast window. I can forecast complete days from {self.ds.Date.min():%a %d %b} to {self.ds.Date.max():%a %d %b}."
        lines = "\n".join(self._fmt(r) for r in rows.itertuples())
        return f"{self._base()}, the forecast {what}:\n\n{lines}\n\n*These are estimates from past patterns, not certainties.*"

    def _peak_time(self, text):
        rows, what = self._select(text)
        if rows.empty: return f"That day is outside the forecast window. I can forecast complete days from {self.ds.Date.min():%a %d %b} to {self.ds.Date.max():%a %d %b}."
        r = rows.loc[rows.Peak_MW.idxmax()]
        return f"{self._base()}, the highest predicted load {what} is about **{r.Peak_MW:,.0f} MW** on **{pd.Timestamp(r.Date):%a %d %b}** around **{r.Peak_Hour}:00**."

    def _highest_day(self, text):
        r = self.ds.loc[self.ds.Peak_MW.idxmax()]
        return f"{self._base()}, the highest-demand day in the next {len(self.ds)} days is **{pd.Timestamp(r.Date):%A %d %b}**, with a peak of about {r.Peak_MW:,.0f} MW ({_STATUS_TEXT[r.Status]})."

    def _alerts(self, text):
        hi = self.ds[self.ds.Status == "HIGH-DEMAND DAY"]; wa = self.ds[self.ds.Status == "WARNING DAY"]
        if hi.empty and wa.empty:
            return f"{self._base()}, **no peak or warning days** are expected in the next {len(self.ds)} days. Every day is normal, so no action is needed."
        out = [f"{self._base()}, for the next {len(self.ds)} days:"]
        if len(hi): out.append("**High-demand days:** " + ", ".join(f"{pd.Timestamp(d):%a %d %b}" for d in hi.Date))
        if len(wa): out.append("**Warning days:** " + ", ".join(f"{pd.Timestamp(d):%a %d %b}" for d in wa.Date))
        return "\n\n".join(out)

    def _advice(self, text):
        act = self.ds[self.ds.Status != "NORMAL"]
        if act.empty: return f"{self._base()}, no day needs action in the next {len(self.ds)} days. Demand stays below the warning level."
        lines = "\n".join(self._fmt(r) for r in act.itertuples())
        return f"{self._base()}, these days need attention:\n\n{lines}"

    def _accuracy(self, text):
        m, n = self.metrics, self.naive; gain = (1 - m["RMSE"] / n["RMSE"]) * 100
        extra = f" Its error is about {gain:.0f}% lower than the naive baseline (repeat yesterday)." if gain > 0.5 else ""
        return (f"On data the model never saw, **{self.model_name}** on {self.dataset} scores **R² {m['R2']:.3f}**, an average error (MAE) of "
                f"**{m['MAE']:,.0f} MW** and an average percentage error of **{m['MAPE']:.1f}%**.{extra} Accuracy falls the further ahead you forecast.")

    def _r2(self, t): return "**R²** shows how much of the ups and downs of demand the model explains. 1 is perfect and 0 is no better than guessing the average. Our best model is above 0.9, so it explains over 90% of the pattern."
    def _mae(self, t): return "**MAE** (mean absolute error) is the average size of the miss, in megawatts. If MAE is 3,000 MW, the forecast is off by about 3,000 MW on average."
    def _rmse(self, t): return "**RMSE** is like MAE but punishes big misses more, so it shows how bad the worst errors are. Lower is better."
    def _mape(self, t): return "**MAPE** is the average miss as a percentage of the real demand. It lets you compare accuracy between datasets of different sizes."
    def _peak_def(self, t):
        return (f"A **peak alert** is raised when the predicted load is above the **85th percentile** of past demand (about {self.m['thr']['peak']:,.0f} MW in this dataset). "
                "The recommendation is to shift heavy HVAC and industrial load and start demand response.")
    def _warning_def(self, t):
        return (f"A **warning** means predicted load is between the 70th percentile (about {self.m['thr']['warn']:,.0f} MW) and the peak level: pre-cool or pre-heat and defer non-critical loads. "
                "**Normal** means demand stays below the warning level, so **no action** is needed.")
    def _threshold(self, t): return "The thresholds are **percentiles of the training demand**: the 85th for a peak alert and the 70th for a warning. The two sliders in the sidebar change them, so an operator can make the system stricter or more cautious."
    def _naive(self, t): return "The **naive baseline** predicts that demand now equals the demand at the same hour yesterday. It is the yardstick: a real model must beat it to be worth using, and ours does."
    def _how_predict(self, t):
        return ("The model **learns patterns from past data**: demand peaks in the evening, drops at weekends and is high in summer and winter. "
                "To forecast, it takes what is already known (recent demand, the same hour yesterday and last week, the hour, day and month, and how far ahead it is predicting) "
                "and applies the learned pattern. It never sees the future. Rules then turn each forecast into normal, warning or peak alert.")
    def _data_used(self, t): return f"The data is hourly PJM electricity demand ({self.dataset}), from {self.first:%b %Y} to {self.last:%b %Y}. The model learns from the first 80% and is tested on the last 20%, which it has never seen."
    def _dataset_size(self, t): return f"{self.dataset} has about **{self.n_hours:,} hourly records**, from {self.first:%d %b %Y} to {self.last:%d %b %Y}."
    def _best_model(self, t): return ("**HistGradientBoosting** is the best in our tests: R² 0.933 on the PJM East data and 0.941 on the 2026 data, ahead of Random Forest (0.918 and 0.925) "
                                      "and the naive baseline (0.785 and 0.849). You can compare them live with the Model dropdown.")
    def _models(self, t): return ("We compare three: a **naive baseline**, a **Random Forest** (many decision trees averaged) and **HistGradientBoosting** (trees built one after another, each fixing the last one's mistakes). "
                                  "Boosting is usually the most accurate here.")
    def _features(self, t): return ("**7 features**: Hour, DayOfWeek, Month, IsWeekend, Lag_24h (load yesterday), Lag_168h (load last week) and Rolling_Mean_24h (average of the previous 24 hours). "
                                    "The column predicted is the hourly demand in MW.")
    def _limits(self, t): return ("Limits: the main model does not use weather or holidays, accuracy falls with forecast distance, errors are larger at the evening peak, and the data ends at "
                                  f"{self.last:%d %b %Y}. The planned improvements are weather and holiday features and longer-range forecasting.")
    def _weather(self, t): return "The main model uses only time and past demand. Temperature and holiday columns are in the 2026 dataset and are tested as an extension; in our test, adding weather cut the overall error by about 18% (using observed weather, so a best case)."
    def _range(self, t): return "The shaded band on the multi-day chart is an **80% range**: about 8 out of 10 real values should fall inside it. A wide band means more uncertainty."
    def _horizon(self, t): return "The system forecasts **1 to 7 days ahead**. Accuracy is best for the next hours and falls with distance. A month ahead would need a different, seasonal approach."
    def _greeting(self, t): return "Hello! I am the Grid Assistant. Ask me about the forecast, alerts, or how this project works. Type **help** for examples."
    def _thanks(self, t): return "You're welcome! Ask me anything else about the forecast or the project."
    def _help(self, t):
        return ("You can ask me things like:\n\n- *Forecast for tomorrow* or *forecast for the next 5 days*\n- *When is the peak demand?* or *Which day has the highest demand?*\n"
                "- *Are there any peak alerts?* or *What should I do?*\n- *How accurate is the model?* or *What is R2?*\n- *How does it predict?*, *Which data is used?*, *Which models?*, *What are the limitations?*")


if __name__ == "__main__":
    from multiday import prepare, fit
    s, r24, r168 = prepare("PJME_hourly.csv", "PJME_MW"); m = fit(s, r24, r168)
    bot = GridAssistant(s, r24, r168, m, {"R2": 0.933, "MAE": 1258, "RMSE": 1682, "MAPE": 3.99}, {"RMSE": 3009}, "HistGradientBoosting", "PJME_hourly.csv")
    for q in ["hello", "forecast for tomorrow", "what will demand be on thursday", "next 3 days", "when is the peak", "which day is busiest",
              "any peak alerts this week?", "what should I do", "how accurate is it", "what is r2", "how does it predict the future",
              "which columns are used", "can it predict next month", "does it use weather", "what is the capital of france", "help"]:
        label, sc = bot.intent(q); print(f"\nQ: {q}   [{label} {sc:.2f}]\n{bot.reply(q)}")