# 🚗 BMW Used Car Valuation & Price Prediction 

Zaawansowany projekt uczenia maszynowego dedykowany automatycznej wycenie samochodów marki BMW na podstawie danych rynkowych z serwisu Otomoto. Model analizuje cechy techniczne i eksploatacyjne pojazdów, oceniając, czy cena ogłoszeniowa stanowi okazję rynkową, czy wartość zawyżoną. Dane zostały zebrane autorskim scraperem z serwisu otomoto.W projekcie zastosowałem porównanie trzech modeli:catboost,lightGBM oraz randomforest. Każdy z modeli operuje na cenach od 90 tysięcy do miliona złotych. 






## 📊 Eksploracyjna Analiza Danych (EDA) i Charakterystyka Rynku

<img width="4800" height="1500" alt="rozklad_zmiennych_bmw" src="https://github.com/user-attachments/assets/431008bc-d9b3-40a7-ac74-f223c26f8e2a" />


**Kluczowe obserwacje z analizy struktury zbioru (segment 90 000 – 1 000 000 PLN):**

* **Silna prawostronna skośność rozkładów:** Wszystkie trzy kluczowe zmienne ciągłe (**Cena**, **Przebieg**, **Wiek**) wykazują wyraźną skośność prawostronną. Z tego powodu jako główną miarę tendencji centralnej przyjęto **medianę** (odporną na wartości skrajne), a przed trenowaniem modeli zastosowano transformację logarytmiczną zmiennej celu (`log(Cena)`).
* **Struktura cenowa (Mediana: 189 000 PLN):** Największe zagęszczenie ofert występuje w przedziale **90 000 – 280 000 PLN**, natomiast długi prawy ogon rozciąga się aż do **800 000 – 1 000 000 PLN** (topowe konfiguracje serii M, X5/X6/X7 oraz Serii 7/8).
* **Dominacja aut salonowych i poleasingowych (Mediana wieku: 3 lata, przebiegu: 51 810 km):** Wyraźny pik przy przebiegu bliskim **0 km** (ponad 1 000 ogłoszeń) oraz wieku **0–1 lat** odzwierciedla duży udział aut nowych i demonstracyjnych z sieci dealerskiej. Drugi zauważalny szczyt w okolicach **3–4 lat** odpowiada standardowemu cyklowi wymiany pojazdów poleasingowych.
* **Nisza pojazdów klasycznych:** Pojedyncze ogłoszenia aut w wieku powyżej **15–20 lat** (sięgające nawet 40 lat), które utrzymują cenę powyżej 90 000 PLN, reprezentują segment egzemplarzy zabytkowych i kolekcjonerskich.









### 📈 Analiza rynkowa: krzywa utraty wartości i struktura sprzedawców

<img width="4800" height="1800" alt="analiza_biznesowa_bmw" src="https://github.com/user-attachments/assets/8042969a-3abc-4a30-94bd-58ad4611c2c9" />


**Wnioski biznesowe i rynkowe:**

* **Największa utrata wartości w pierwszych 2 latach:** Najbardziej gwałtowny spadek ceny następuje tuż po opuszczeniu salonu — mediana ceny aut nowych spada z ok. **335 000 PLN** (wersje standardowe) oraz **370 000 PLN** (wersje M / M-Power) do poziomu ok. **193 000 – 210 000 PLN** w 2. roku eksploatacji (utrata ok. 37–48% wartości). Po 4. roku życia krzywa amortyzacji wyraźnie się wypłaszcza.
* **Ochrona wartości w starszych wersjach M / M-Power:** Od 8. roku eksploatacji wzwyż warianty sportowe wyraźnie wolniej tracą na wartości niż modele bazowe. Podczas gdy standardowe BMW tanieją stopniowo do ok. **98 000 PLN** w wieku 12 lat, wersje **M / M-Power** utrzymują stabilny poziom **118 000 – 126 000 PLN** z lekką tendencją wzrostową po 10. roku (efekt popytu entuzjastów na limitowane i mocne jednostki). *(Przejściowe przecięcie krzywych w 2.–3. roku wynika ze struktury próby — w grupie standardowej dominują wówczas flagowe SUV-y serii X5/X6/X7 oraz Seria 7).*
* **Wyraźna polaryzacja według typu sprzedawcy:** Podmioty profesjonalne (**Firma** — dealerzy, firmy leasingowe, komisy) dominują w wyższej półce cenowej z medianą **225 000 PLN** (rozstęp ćwiartkowy IQR: **150 000 – 310 000 PLN**, górny wąs do **550 000 PLN**). **Osoby prywatne** oferują głównie tańsze, starsze egzemplarze z medianą **145 000 PLN** (IQR: **110 000 – 205 000 PLN**).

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
 





---

## 🏆 Pogłębiona Diagnostyka Modelu Docelowego (CatBoost Regressor)

> Ze względu na uzyskanie najlepszych wyników walidacyjnych oraz najwyższej stabilności w teście 5-Fold CV, poniższa analiza błędów oraz interpretowalności (**SHAP**) dotyczy wyłącznie zwycięskiego modelu **CatBoost Regressor**.

    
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



### 🔍 Wyjaśnialność modelu (SHAP Summary Plot)

<img width="2337" height="2813" alt="shap_summary_catboost" src="https://github.com/user-attachments/assets/b56d058c-e012-4c0e-b414-9fe747d4be27" />


**Wnioski biznesowe i interpretacja działania modelu (CatBoost):**

* **Główne determinanty wartości pojazdu:** Największy wpływ na wycenę mają parametry układu napędowego (**`Pojemność`**, **`Moc`**), czynniki wieku i cyklu życia modelu (**`Wiek`**, **`Rocznik`**, **`Generacja`**), główna seria modelowa (**`Seria_Main`**) oraz **`Przebieg`**.
* **Zgodność kierunkowa z logiką rynkową:**
  * **Silnik i osiągi:** Wysoka pojemność i moc (czerwone punkty po prawej stronie osi) generują najsilniejszy dodatni wpływ na cenę (efekt topowych jednostek R6/V8 oraz wersji wysokoprężnych i benzynowych o dużej mocy).
  * **Amortyzacja i zużycie:** Rosnący wiek oraz przebieg (czerwone punkty po lewej stronie) jednoznacznie obniżają wycenę, podczas gdy auta młode i z niskim przebiegiem (niebieskie punkty po prawej) zyskują wyraźną premię cenową.
* **Walidacja autorskiej inżynierii cech:** Zaprojektowane zmienne domenowe — w tym wysilenie jednostki (**`Moc_Z_Pojemnosci`**), relatywna moc w ramach serii (**`Stosunek_Mocy_Do_Serii`**) oraz flagi binarne (**`Is_M_Power`**, **`Is_xDrive`**) — wykazują wyraźną separację punktów po obu stronach osi zerowej. Potwierdza to, że model poprawnie wycenia rynkową dopłatę za napęd na cztery koła xDrive oraz wersje M / M-Power.
* **Znaczenie zmiennych kategorycznych:** Cechy opisowe (widoczne na wykresie w kolorze szarym, m.in. **`Generacja`**, **`Seria_Main`**, **`Kraj pochodzenia`**, **`Stan`**) mają szeroki rozrzut wartości SHAP, co potwierdza skuteczność natywnej obsługi zmiennych kategorycznych przez algorytm CatBoost.


## ⚠️ Ograniczenia Modelu i Danych (Limitations & Future Work)

Mimo wysokiej skuteczności modelu w walidacji krzyżowej (**R² = 0.9275**, **MAPE = 9.72%**), jego praktyczne zastosowanie wiąże się z kilkoma ograniczeniami wynikającymi ze struktury danych ogłoszeniowych:

* **Brak pełnej specyfikacji wyposażenia (potrzeba integracji z dekoderem VIN):** Model bazuje wyłącznie na ustrukturyzowanych parametrach technicznych dostępnych w tabeli ogłoszenia. W segmencie premium (zwłaszcza powyżej 350 000 PLN) indywidualna konfiguracja — np. pakiety *BMW Individual*, zawieszenie adaptacyjne, hamulce węglowo-ceramiczne czy systemy nagłośnienia hi-end — potrafi podnieść wartość pojazdu o kilkadziesiąt tysięcy złotych przy identycznym roczniku, mocy i przebiegu. Wzbogacenie zbioru o dane z dekodera VIN znacząco zredukowałoby błędy w górnym przedziale cenowym.
* **Pominięcie treści opisu i modyfikacji pojazdu (potencjał dla NLP):** W obecnej wersji nie analizowano nieustrukturyzowanego opisu tekstowego ogłoszenia. Zastosowanie przetwarzania języka naturalnego (NLP / ekstrakcji słów kluczowych) pozwoliłoby uwzględnić zarówno dodatkowe pakiety wyposażenia, jak i przeprowadzone modyfikacje mechaniczne lub wizualne (np. chiptuning, sportowe układy wydechowe, pakiety aerodynamiczne), które silnie różnicują wycenę rynkową.
* **Brak historii szkodowości oraz liczby właścicieli:** Zbiór nie zawiera zweryfikowanych informacji o bezwypadkowości pojazdu, historii serwisowej (ASO) ani liczbie dotychczasowych właścicieli (dane z raportów historii pojazdu), które na rynku wtórnym bezpośrednio przekładają się na poziom ceny i czas sprzedaży.
* **Ceny ofertowe zamiast transakcyjnych:** Dane pozyskane z serwisu ogłoszeniowego odzwierciedlają ceny wywoławcze sprzedających, które zazwyczaj zawierają kilkukilkuprocentowy bufor negocjacyjny względem realnych kwot transakcyjnych.

AUTOR: 
Michał Proskurnicki, student 3 roku informatyki i ekonometrii UEP.








