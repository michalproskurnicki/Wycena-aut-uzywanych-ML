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
 


    
### 🎯 Rozkład błędów predykcji (Walidacja Out-of-Fold)

Aby ocenić praktyczną użyteczność modelu z perspektywy biznesowej, przeanalizowano rozkład względnych błędów predykcji na wszystkich danych walidacyjnych z 5-krotnej walidacji krzyżowej (*Out-of-Fold* — każda wycena pochodzi z modelu, który nie widział danego ogłoszenia podczas treningu):

| Próg błędu względnego | Odsetek ogłoszeń | Interpretacja biznesowa |
| :--- | :---: | :--- |
| **Błąd < 10%** | **65.91%** | Wysoka precyzja wyceny (mieści się w standardowym marginesie negocjacyjnym na rynku wtórnym) |
| **Błąd < 15%** | **82.25%** | Wycena rynkowa w pełni użyteczna biznesowo (ponad 4 na 5 pojazdów) |
| **Błąd < 20%** | **90.41%** | Bezpieczny przedział szacunkowy dla wstępnej wyceny (9 na 10 ofert) |
| **Błąd < 30%** | **96.55%** | Pokrycie niemal całego rynku z wyłączeniem skrajnych przypadków |

**Wnioski analityczne:**
* **Gotowość do automatyzacji wyceny:** Dla **82.25%** ogłoszeń błąd predykcji nie przekracza **15%**, a dla niemal dwóch trzecich rynku (**65.91%**) wynosi poniżej **10%**. W praktyce biznesowej (np. w firmie leasingowej lub sieci komisów) pozwala to na zautomatyzowanie wstępnej wyceny większości pojazdów bez konieczności ręcznej weryfikacji przez rzeczoznawcę.
* **Identyfikacja przypadków wymagających ręcznej oceny:** Jedynie **3.45%** ofert generuje błąd powyżej **30%**. Są to głównie egzemplarze kolekcjonerskie, limitowane edycje lub pojazdy z unikalnym wyposażeniem indywidualnym (np. *BMW Individual*, pakiety karbonowe), których wartość wykracza poza standardowe parametry techniczne dostępne w ogłoszeniu.


### 📉 Diagnostyka reszt i analiza heteroskedastyczności

<img width="3000" height="1800" alt="wykres_reszt_heteroskedastycznosc" src="https://github.com/user-attachments/assets/8fd72c77-ab2d-4e8c-ac46-420b419f003a" />


**Wnioski analityczne z wykresu reszt (`Cena rzeczywista - Cena przewidywana`):**

* **Brak obciążenia systematycznego (Unbiasedness):** Chmura punktów układa się symetrycznie po obu stronach linii zerowej (`y = 0`) w całym badanym przedziale cenowym. Oznacza to, że model nie ma tendencji do systematycznego zawyżania ani zaniżania wartości pojazdów.
* **Obecność heteroskedastyczności (kształt lejka):** Wariancja błędów predykcji nie jest stała w całym zakresie cen. Dla aut z najliczniejszego przedziału (**90 000 – 250 000 PLN**) błędy są mocno skoncentrowane blisko zera (odchylenia mieszczą się zazwyczaj w granicach **±25–30 tys. PLN**). Powyżej **350 000 – 400 000 PLN** rozrzut reszt wyraźnie się rozszerza.
* **Przyczyna rynkowa i biznesowa:** Rosnący rozrzut błędów w górnym segmencie wynika z dwóch czynników: mniejszej gęstości ogłoszeń powyżej 400 tys. PLN oraz ogromnego wpływu indywidualnej konfiguracji wyposażenia (np. pakiety *BMW Individual*, hamulce węglowo-ceramiczne, zawieszenie adaptacyjne czy wersje limitowane), które mogą podnieść cenę auta o ponad 100 tys. PLN przy identycznych parametrach bazowych (rocznik, moc, przebieg).
* **Potwierdzenie zasadności transformacji `Log-Target`:** Zaobserwowana heteroskedastyczność w wartościach bezwzględnych (PLN) stanowi bezpośrednie uzasadnienie statystyczne dla trenowania modelu na zlogarytmowanej cenie (`np.log(Cena)`), co pozwala utrzymać stabilny błąd procentowy (MAPE) niezależnie od półki cenowej samochodu.








