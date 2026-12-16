# 🚗 BMW Used Car Valuation & Price Prediction 

Zaawansowany projekt uczenia maszynowego dedykowany automatycznej wycenie samochodów marki BMW na podstawie danych rynkowych z serwisu Otomoto. Model analizuje cechy techniczne i eksploatacyjne pojazdów, oceniając, czy cena ogłoszeniowa stanowi okazję rynkową, czy wartość zawyżoną. Dane zostały zebrane autorskim scraperem z serwisu otomoto.W projekcie zastosowałem porównanie trzech modeli:catboost,lightGBM oraz randomforest. Każdy z modeli operuje na cenach od 90 tysięcy do Miliona złotych. 

---

## 📊 Wyniki i porównanie modeli:

<img width="695" height="689" alt="image" src="https://github.com/user-attachments/assets/068d32e4-3066-45b4-a145-0a8961e9d347" />



---
## 🛠️ Architektura i Zaawansowane Techniki

* **Czyszczenie danych i filtracja domeny:**
  * Ekstrakcja czystych wartości numerycznych za pomocą wyrażeń regularnych (`clean_hard`) oraz usunięcie duplikatów na podstawie 6 kluczowych atrybutów pojazdu (`Cena`, `Moc`, `Pojemność`, `Rocznik`, `Przebieg`, `Seria/Model`).
  * Zawężenie zbioru do segmentu aut klasy premium (**90 000 – 1 000 000 PLN**) oraz odfiltrowanie anomalii rynkowych (np. aut o mocy $\le 50\text{ KM}$ lub z przebiegiem $\le 1000\text{ km}$, które nie są oznaczone jako nowe).

* **Inżynieria cech (Feature Engineering):**
  * **Cechy bezwzględne i domenowe:** Wyznaczenie wieku pojazdu (`Wiek`), średniego rocznego zużycia (`Przebieg_Roczny`), wysilenia jednostki napędowej (`Moc_Z_Pojemnosci`), a także ekstrakcja głównej serii modelowej (`Seria_Main`) i flag binarnych (`Is_M_Power`, `Is_xDrive`, `Is_Electric_Hybrid`) przy użyciu wyrażeń regularnych (`regex`).
  * **Cechy relatywne obliczane wewnątrz walidacji (bez wycieku danych):** Wyznaczenie odchylenia przebiegu względem średniej dla danego rocznika (`Odchylenie_Przebiegu`) oraz stosunku mocy silnika do średniej w danej serii (`Stosunek_Mocy_Do_Serii`). Statystyki agregujące wyliczane są wyłącznie na zbiorze treningowym w ramach każdej fałdy, co całkowicie eliminuje zjawisko *data leakage*.

* **Transformacja zmiennej celu (`Log-Target`):**
  * Trenowanie modeli na zlogarytmowanej cenie pojazdu (`np.log(Cena)`), co stabilizuje wariancję przy dużej rozpiętości cenowej (od 90 tys. do 1 mln PLN) i poprawia dopasowanie do rozkładu prawostronnie skośnego, a następnie odwrócenie transformacji (`np.exp()`) przed wyliczeniem finalnych metryk w PLN.

* **Walidacja i zapobieganie przeuczeniu (Overfitting):**
  * Zastosowanie **5-krotnej walidacji krzyżowej (`5-Fold Cross-Validation`)** z tasowaniem (`shuffle=True`) oraz natywną obsługą 9 zmiennych kategorycznych w modelu **CatBoost Regressor** (bez konieczności stosowania *One-Hot Encodingu*).
  * Kontrola złożoności drzewa i regularyzacja parametrów modelu (`depth=6`, `learning_rate=0.03`, `l2_leaf_reg=7.0`, `subsample=0.8`), co pozwoliło uzyskać wysoką zdolność generalizacji na danych walidacyjnych.


## 💻 Stack Technologiczny

* **Język:** Python
* **Machine Learning:** CatBoost, Scikit-learn (Isolation Forest, train_test_split, metryki)
* **Przetwarzanie Danych:** Pandas, NumPy

  ## 📊 Wyniki Ewaluacji Modelu

Model został przetestowany na wydzielonej próbie testowej (20% danych) z zachowaniem pełnej rygorystyki braku wycieku danych:

* **R² Score:** `0.9117` (model objaśnia 91.17% wariancji cen samochodów)
* **MAPE:** `9.44%` (średni błąd względny predykcji wynosi poniżej 10%)
* **MAE:** `18 616 PLN`

### 🎯 Dystrybucja Błędów Predykcji (Wskaźnik Dokładności Wyceny)

| Tolerancja Błędu (%) | Udział Predykcji w Przedziale | Interpretacja |
| :---: | :---: | :--- |
| **<= 5%** | **37.35%** | Niemal idealne odzwierciedlenie wartości rynkowej |
| **<= 10%** | **65.53%** | Dwie trzecie aut wycenionych z bardzo wysoką precyzją |
| **<= 15%** | **82.49%** | Zdecydowana większość próby w wąskim marginesie błędu |
| **<= 20%** | **91.52%** | Model poprawnie szacuje wartość ponad 9 na 10 pojazdów |
| **<= 30%** | **97.26%** | Wyeliminowanie rażących pomyłek wyceny |

## 🔍 Interpretowalność Modelu i Analiza Ważności Cech (Explainable AI - XAI)
> Analiza mechanizmu podejmowania decyzji przez model (otwarcie „czarnej skrzynki”) przy użyciu wartości **SHAP** oraz **CatBoost Feature Importance**. Wykresy przedstawiają cechy, na których model bazuje podczas generowania predykcji.

<img width="100%" alt="CatBoost Feature Importance" src="https://github.com/user-attachments/assets/9feee5c9-92d5-4c4e-a4b7-ff74a798859c" />

<img width="100%" alt="SHAP Summary Plot" src="https://github.com/user-attachments/assets/6003aba2-62f5-4ca1-ad94-543c0b63c37b" />

> 🚧 **Status projektu:** *Work in Progress (WIP)*  
> Główny pipeline Machine Learning (CatBoost, Isolation Forest, Feature Engineering oraz ewaluacja $R^2 = 0.91$, MAPE $= 9.4\%$) jest w pełni funkcjonalny i przetestowany.  
> **W trakcie realizacji i planowane rozszerzenia:**
> * Szczegółowa, pogłębiona interpretacja i opisy wykresów **SHAP** oraz **Feature Importance**.
> * Wdrożenie interfejsu **API** (FastAPI/Flask) do predykcji cen w czasie rzeczywistym.
> * Potencjalne dalsze usprawnienia (np. dodanie nowych cech z treści ogłoszeń lub konteneryzacja za pomocą Docker).

## Autor MIchał Proskurnicki 3 rok informatyki i ekonometrii UEP.



