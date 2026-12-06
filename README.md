# Numerical Differentiation in Python
### Finite Differences and Richardson Extrapolation

Presentation project for the **Numerical Analysis** course (Topic 6: *Numerical Differentiation*).
The repository contains Python code that solves the lecture examples using the lecture formulas,
with Matplotlib plots and an animation that make the error behaviour easy to explain.

| | |
|---|---|
| **Course** | Numerical Analysis |
| **Instructor** | Dr. Ismail |
| **Faculty** | Faculty of Engineering, Kafrelsheikh University |

## Team Members

1. Magdy Hamada Mohamed Hegazy
2. Ali Ali Ali El-Gunaidy
3. Abdelrahman Mohamed Mourad
4. Abdelaziz Mostafa Farag
5. Mahmoud Atef
6. Fathy Essam Zein
7. Abdelhamid Gamal Abdelhamid
8. Omar Wael
9. Ammar Ahmed Mousa
10. Abdelaziz Ashraf Abdelhakim

---

## Topics Covered

| # | Topic | Lecture example |
|---|-------|-----------------|
| 1 | Forward, Backward and Central Difference | `f(x) = -0.1x⁴ - 0.15x³ - 0.5x² - 0.25x + 1.2` at `x = 0.5`, `h = 0.5` and `h = 0.25` |
| 2 | Richardson Extrapolation (one step) | same function, `h₁ = 0.5`, `h₂ = 0.25` |
| 3 | Richardson Extrapolation Table | `f(x) = x^cos(x)` at `x = 0.6`, `h = 0.1`, obtain `D(2,2)` |

## Formulas Used

**First derivative (from Taylor's theorem)**

| Method | Formula | Error order |
|--------|---------|-------------|
| Forward | `f'(x) ≈ [f(x+h) − f(x)] / h` | `O(h)` |
| Backward | `f'(x) ≈ [f(x) − f(x−h)] / h` | `O(h)` |
| Central | `f'(x) ≈ [f(x+h) − f(x−h)] / (2h)` | `O(h²)` |

**Richardson extrapolation** (with `φ(h)` = central difference)

```
f'(x) ≈ 4/3 · φ(h/2) − 1/3 · φ(h)          error O(h⁴)
```

**Richardson table**

```
D(n,0) = φ(h / 2ⁿ)
D(n,m) = 4ᵐ/(4ᵐ − 1) · D(n,m−1) − 1/(4ᵐ − 1) · D(n−1,m−1)
```

The best estimate is the last diagonal entry `D(n,n)`.

---

## Repository Structure

```
.
├── README.md
├── requirements.txt
├── notebooks/                          # Jupyter notebooks (recommended for presenting)
│   ├── 01_first_order_differences.ipynb
│   ├── 02_richardson_extrapolation.ipynb
│   ├── 03_richardson_table.ipynb
│   └── numerical_differentiation.ipynb # all three parts in one notebook
├── scripts/                            # same code as plain Python scripts
│   ├── 01_first_order_differences.py
│   ├── 02_richardson_extrapolation.py
│   └── 03_richardson_table.py
└── docs/                               # explanation / presentation file
```

---

## Getting Started

**1. Clone the repository**

```bash
git clone https://github.com/<your-username>/<repository-name>.git
cd <repository-name>
```

**2. Install the requirements** (Python 3.8+)

```bash
pip install -r requirements.txt
```

**3. Run**

*Option A — Jupyter Notebook (recommended for the presentation):*

```bash
jupyter notebook notebooks/
```

Open a notebook and run the cells from top to bottom (**Kernel → Restart & Run All**).

*Option B — Python scripts:*

```bash
python scripts/01_first_order_differences.py
python scripts/02_richardson_extrapolation.py
python scripts/03_richardson_table.py
```

Each script prints the results in the terminal, shows the plots, and saves them as PNG files in the current folder.
The first script also saves an animation (`01_error_animation.gif`).

---

## Results

### 1. Forward / Backward / Central difference — `f'(0.5)`, true value `−0.9125`

| Method | h = 0.5 estimate | Error | h = 0.25 estimate | Error |
|--------|-----------------:|------:|------------------:|------:|
| Forward | −1.4500 | 58.9 % | −1.1547 | 26.5 % |
| Backward | −0.5500 | 39.7 % | −0.7141 | 21.7 % |
| Central | −1.0000 | 9.6 % | −0.9344 | 2.4 % |

Halving `h` roughly **halves** the error of Forward/Backward (`O(h)`) and roughly **quarters** the error of Central (`O(h²)`).

> The lecture slide shows −1.155 for Forward at `h = 0.25` because `f(0.75)` was rounded to 0.6363;
> the code uses full precision (−1.1547). Both are the same method.

### 2. Richardson extrapolation — `f'(0.5)`

| Quantity | Value | Error |
|----------|------:|------:|
| φ(0.5) | −1.000000 | 9.59 % |
| φ(0.25) | −0.934375 | 2.40 % |
| Richardson `4/3·φ(0.25) − 1/3·φ(0.5)` | **−0.912500** | ≈ 0 (exact) |

The result is exact for this example because the remaining `O(h⁴)` error term depends on `f⁽⁵⁾(x)`, which is zero for a 4th-degree polynomial.

### 3. Richardson table — `f(x) = x^cos(x)` at `x = 0.6`, `h = 0.1`

|  | m = 0 | m = 1 | m = 2 |
|---|------:|------:|------:|
| n = 0 (h) | 1.08483 | | |
| n = 1 (h/2) | 1.08988 | 1.09156 | |
| n = 2 (h/4) | 1.09115 | 1.09157 | **1.09157** |

Best estimate: `D(2,2) = 1.09157`, matching the lecture.

---

## Features

- Modular functions (`forward_difference`, `backward_difference`, `central_difference`, `phi`, `richardson_step`, `richardson_table`) that work with **any** Python function `f(x)`.
- Relative error computed against the exact derivative: `|(true − approx) / true| × 100`.
- Step-by-step printed calculations that follow the lecture slides.
- Plots: slope lines vs. the true tangent, error bar charts, the Richardson table as a picture, and error curves.
- **Animation** of the error while `h` shrinks (log-log plot showing slopes 1 and 2).
- Optional order-of-accuracy check with `sin(x)` (not in the lecture) showing observed orders ≈ 2 (central) and ≈ 4 (Richardson).

## Requirements

- Python 3.8+
- `numpy`, `matplotlib`
- `notebook` (only for the `.ipynb` files); `pillow` (only to save the GIF animation)

## License

This project is for educational purposes. Add a license of your choice if you want others to reuse it.
