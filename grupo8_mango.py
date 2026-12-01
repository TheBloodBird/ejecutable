# -*- coding: utf-8 -*-
import tkinter as tk
from tkinter import ttk, filedialog, messagebox
import time
import threading
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("TkAgg")
from matplotlib.figure import Figure
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg

APP_TITLE = "GRUPO 8 | Enfriamiento de pulpa de mango"

def thomas(sub, diag, sup, rhs):
    a = np.array(sub, dtype=float).copy()
    b = np.array(diag, dtype=float).copy()
    c = np.array(sup, dtype=float).copy()
    d = np.array(rhs, dtype=float).copy()
    n = len(b)
    for i in range(1, n):
        if abs(b[i-1]) < 1e-14:
            raise ZeroDivisionError("Pivote casi nulo en algoritmo de Thomas.")
        factor = a[i-1] / b[i-1]
        b[i] -= factor * c[i-1]
        d[i] -= factor * d[i-1]
    x = np.empty(n)
    x[-1] = d[-1] / b[-1]
    for i in range(n-2, -1, -1):
        x[i] = (d[i] - c[i] * x[i+1]) / b[i]
    return x

def resolver_calor(metodo, L, T0, Ts, alpha, tf, Nx, dt_objetivo):
    if metodo not in ("Explicito", "Implicito", "Crank-Nicolson"):
        raise ValueError("Método numérico no reconocido.")
    if L <= 0 or alpha <= 0 or tf <= 0 or dt_objetivo <= 0 or Nx < 3:
        raise ValueError("Parámetros fuera de rango.")
    dx = L / (Nx - 1)
    dt_usado = float(dt_objetivo)
    if metodo == "Explicito":
        dt_max_estable = 0.45 * dx**2 / alpha
        if dt_usado > dt_max_estable:
            dt_usado = dt_max_estable
    nsteps = int(np.ceil(tf / dt_usado))
    dt = tf / nsteps
    r = alpha * dt / dx**2
    if metodo == "Explicito" and r > 0.5 + 1e-12:
        raise ValueError("No se cumple la condición de estabilidad del método explícito.")
    x = np.linspace(0, L, Nx)
    T = np.full(Nx, T0, dtype=float)
    T[0], T[-1] = Ts, Ts
    nint = Nx - 2
    if metodo == "Implicito":
        sub = np.full(nint-1, -r)
        diag = np.full(nint, 1 + 2*r)
        sup = np.full(nint-1, -r)
    elif metodo == "Crank-Nicolson":
        sub = np.full(nint-1, -r/2)
        diag = np.full(nint, 1 + r)
        sup = np.full(nint-1, -r/2)
    tiempos = [0.0]
    temperaturas_centro = [float(T[Nx//2])]
    perfiles = [T.copy()]
    for n in range(nsteps):
        anterior = T.copy()
        if metodo == "Explicito":
            T[1:-1] = anterior[1:-1] + r * (
                anterior[:-2] - 2*anterior[1:-1] + anterior[2:])
        elif metodo == "Implicito":
            rhs = anterior[1:-1].copy()
            rhs[0] += r * Ts
            rhs[-1] += r * Ts
            T[1:-1] = thomas(sub, diag, sup, rhs)
        else:
            rhs = ((r/2)*anterior[:-2] + (1-r)*anterior[1:-1]
                   + (r/2)*anterior[2:])
            rhs[0] += (r/2)*Ts
            rhs[-1] += (r/2)*Ts
            T[1:-1] = thomas(sub, diag, sup, rhs)
        T[0], T[-1] = Ts, Ts
        tiempos.append((n+1)*dt)
        temperaturas_centro.append(float(T[Nx//2]))
        perfiles.append(T.copy())
    return {
        "metodo": metodo, "x": x, "tiempo": np.array(tiempos),
        "T_centro": np.array(temperaturas_centro),
        "perfiles": np.array(perfiles), "dx": dx, "dt": dt,
        "r": r, "nsteps": nsteps
    }

class MangoApp(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title(APP_TITLE)
        self.geometry("1220x820")
        self.minsize(980, 680)
        self.results = {}
        self.tables = {}
        self.reference = None
        self.error_profiles = {}
        self._build_ui()

    def _build_ui(self):
        header = ttk.Frame(self, padding=12)
        header.pack(fill="x")
        ttk.Label(header, text="GRUPO 8", font=("Segoe UI", 20, "bold")).pack(anchor="w")
        ttk.Label(header, text="Simulación numérica del enfriamiento de pulpa de mango | Ecuación de calor 1D").pack(anchor="w")

        params = ttk.LabelFrame(self, text="Parámetros de simulación", padding=10)
        params.pack(fill="x", padx=12, pady=5)
        defaults = [
            ("Espesor total L (m)", "0.01"),
            ("Temperatura inicial T0 (°C)", "35"),
            ("Temperatura superficial Ts (°C)", "5"),
            ("Difusividad alpha (m²/s)", "1.2e-7"),
            ("Tiempo total (min)", "30"),
            ("Nodos espaciales Nx", "21"),
            ("Paso temporal solicitado dt (s)", "10"),
        ]
        self.vars = {}
        for i, (label, default) in enumerate(defaults):
            row, col = divmod(i, 4)
            ttk.Label(params, text=label).grid(row=row*2, column=col, sticky="w", padx=5, pady=(3,0))
            var = tk.StringVar(value=default)
            self.vars[label] = var
            ttk.Entry(params, textvariable=var, width=16).grid(row=row*2+1, column=col, sticky="w", padx=5, pady=(0,5))

        controls = ttk.Frame(self, padding=(12, 5))
        controls.pack(fill="x")
        self.run_button = ttk.Button(controls, text="Ejecutar simulación", command=self.run)
        self.run_button.pack(side="left")
        self.export_button = ttk.Button(controls, text="Exportar resultados a Excel", command=self.export, state="disabled")
        self.export_button.pack(side="left", padx=8)
        self.status = tk.StringVar(value="Parámetros iniciales del notebook cargados. Ejecuta la simulación.")
        ttk.Label(controls, textvariable=self.status).pack(side="left", padx=8)

        self.tabs = ttk.Notebook(self)
        self.tabs.pack(fill="both", expand=True, padx=12, pady=8)
        self.frames = {}
        for name in ["Resumen", "Temperatura central", "Perfiles espaciales", "Errores transitorios",
                     "Estabilidad", "Refinamiento espacial", "Refinamiento temporal", "Recomendaciones"]:
            frame = ttk.Frame(self.tabs)
            self.tabs.add(frame, text=name)
            self.frames[name] = frame
        ttk.Label(self.frames["Resumen"], text="Ejecuta la simulación para ver las métricas y tablas.").pack(pady=25)

    def get_params(self):
        vals = {k: float(v.get().strip()) for k, v in self.vars.items()}
        L = vals["Espesor total L (m)"]
        T0 = vals["Temperatura inicial T0 (°C)"]
        Ts = vals["Temperatura superficial Ts (°C)"]
        alpha = vals["Difusividad alpha (m²/s)"]
        tf = vals["Tiempo total (min)"] * 60.0
        Nx = int(vals["Nodos espaciales Nx"])
        dt = vals["Paso temporal solicitado dt (s)"]
        if L <= 0 or alpha <= 0 or tf <= 0 or dt <= 0:
            raise ValueError("L, difusividad, tiempo y paso temporal deben ser positivos.")
        if Nx < 3:
            raise ValueError("El número de nodos Nx debe ser como mínimo 3.")
        return L, T0, Ts, alpha, tf, Nx, dt

    def run(self):
        try:
            params = self.get_params()
        except Exception as exc:
            messagebox.showerror("Parámetros inválidos", str(exc))
            return
        self.run_button.config(state="disabled")
        self.export_button.config(state="disabled")
        self.status.set("Calculando los tres métodos y la referencia fina...")
        threading.Thread(target=self._worker, args=(params,), daemon=True).start()

    def _worker(self, p):
        try:
            L, T0, Ts, alpha, tf, Nx, dt = p
            results, cpu, errors = {}, {}, {}
            for method in ["Explicito", "Implicito", "Crank-Nicolson"]:
                start = time.perf_counter()
                try:
                    results[method] = resolver_calor(method, L, T0, Ts, alpha, tf, Nx, dt)
                    errors[method] = ""
                except ValueError as exc:
                    errors[method] = str(exc)
                cpu[method] = time.perf_counter() - start
            if not results:
                raise RuntimeError("Ningún método pudo ejecutarse.")
            Nx_ref = max(81, 4*(Nx-1)+1)
            dt_ref = min(dt/4, 1.0)
            reference = resolver_calor("Crank-Nicolson", L, T0, Ts, alpha, tf, Nx_ref, dt_ref)
            tables, error_profiles = self._build_results(results, cpu, reference, p, errors)
            self.after(0, lambda: self._finish(results, cpu, reference, tables, error_profiles, p))
        except Exception as exc:
            self.after(0, lambda msg=str(exc): self._failed(msg))

    def _build_results(self, results, cpu, reference, p, execution_errors):
        L, T0, Ts, alpha, tf, Nx, dt = p
        mins = np.arange(0, tf/60.0 + 0.001, 2.0)
        rows = []
        for tmin in mins:
            row = {"Tiempo (min)": tmin}
            for method, res in results.items():
                row[method + " (°C)"] = np.interp(tmin*60, res["tiempo"], res["T_centro"])
            rows.append(row)
        temp_table = pd.DataFrame(rows)

        stability_rows = []
        for nodes in sorted(set([max(3, Nx//2), Nx, 2*Nx-1, 4*Nx-3])):
            dx_test = L/(nodes-1)
            for dt_test in [dt, dt/2, dt/4, dt/8]:
                r_test = alpha*dt_test/dx_test**2
                stability_rows.append({
                    "Nodos (Nx)": nodes, "Delta x (m)": dx_test,
                    "Delta t evaluado (s)": dt_test, "r": r_test,
                    "Resultado": "Estable (Cumple)" if r_test <= 0.5 + 1e-12 else "Inestable (Rechaza)"
                })
        stability_table = pd.DataFrame(stability_rows)

        xref, tref_final = reference["x"], reference["perfiles"][-1]
        dx_rows = []
        for nodes in sorted(set([max(5, Nx//2), Nx, 2*Nx-1, 4*Nx-3])):
            dx_test = L/(nodes-1)
            dt_stable = min(dt, 0.4*dx_test**2/alpha)
            res = resolver_calor("Crank-Nicolson", L, T0, Ts, alpha, tf, nodes, dt_stable)
            ref_interp = np.interp(res["x"], xref, tref_final)
            err = res["perfiles"][-1] - ref_interp
            dx_rows.append({
                "Nodos (Nx)": nodes, "Delta x (m)": res["dx"], "Delta t (s)": res["dt"],
                "RMSE (°C)": np.sqrt(np.mean(err**2)),
                "Error maximo (°C)": np.max(np.abs(err))
            })
        dx_table = pd.DataFrame(dx_rows)

        dt_rows = []
        for dt_test in [dt, dt/2, dt/4, dt/8]:
            res = resolver_calor("Crank-Nicolson", L, T0, Ts, alpha, tf, Nx, dt_test)
            ref_interp = np.interp(res["x"], xref, tref_final)
            err = res["perfiles"][-1] - ref_interp
            dt_rows.append({
                "Delta t (s)": res["dt"], "Nodos (Nx)": Nx,
                "RMSE (°C)": np.sqrt(np.mean(err**2)),
                "Error maximo (°C)": np.max(np.abs(err))
            })
        dt_table = pd.DataFrame(dt_rows)

        metric_rows = []
        for method in ["Explicito", "Implicito", "Crank-Nicolson"]:
            if method not in results:
                metric_rows.append({"Metodo": method, "Tiempo CPU (s)": cpu[method],
                                    "Estabilidad": "N/A", "Ejecutado": "No",
                                    "r": np.nan, "Delta t efectivo (s)": np.nan, "Pasos": np.nan,
                                    "RMSE final vs referencia (°C)": np.nan,
                                    "Detalle": execution_errors.get(method, "")})
                continue
            res = results[method]
            ref_interp = np.interp(res["x"], xref, tref_final)
            err = res["perfiles"][-1] - ref_interp
            stable = res["r"] <= 0.5 + 1e-12 if method == "Explicito" else True
            metric_rows.append({
                "Metodo": method, "Tiempo CPU (s)": cpu[method],
                "Estabilidad": "Estable" if stable else "Inestable", "Ejecutado": "Si",
                "r": res["r"], "Delta t efectivo (s)": res["dt"], "Pasos": res["nsteps"],
                "RMSE final vs referencia (°C)": np.sqrt(np.mean(err**2)),
                "Detalle": ""
            })
        metrics = pd.DataFrame(metric_rows)

        err_rows, error_profiles = [], {}
        for tmin in [2.0, 4.0, 6.0]:
            ref_idx = np.abs(reference["tiempo"] - tmin*60).argmin()
            ref_profile = reference["perfiles"][ref_idx]
            ref_common = np.interp(results["Crank-Nicolson"]["x"], xref, ref_profile)
            error_profiles[tmin] = {}
            for method, res in results.items():
                idx = np.abs(res["tiempo"] - tmin*60).argmin()
                err_profile = res["perfiles"][idx] - np.interp(res["x"], xref, ref_profile)
                error_profiles[tmin][method] = (res["x"]*1000, err_profile)
                err_rows.append({"Tiempo (min)": tmin, "Metodo": method,
                                 "RMSE (°C)": np.sqrt(np.mean(err_profile**2))})
        transient_errors = pd.DataFrame(err_rows)
        return {
            "Temperaturas_centrales": temp_table,
            "Estabilidad": stability_table,
            "Refinamiento_espacial": dx_table,
            "Refinamiento_temporal": dt_table,
            "Metricas": metrics,
            "Errores_transitorios": transient_errors
        }, error_profiles

    def _failed(self, msg):
        self.run_button.config(state="normal")
        self.status.set("La simulación no pudo completarse.")
        messagebox.showerror("Error de simulación", msg)

    def _finish(self, results, cpu, reference, tables, error_profiles, p):
        self.results, self.cpu, self.reference = results, cpu, reference
        self.tables, self.error_profiles = tables, error_profiles
        self.render(p)
        self.run_button.config(state="normal")
        self.export_button.config(state="normal")
        self.status.set("Simulación completada correctamente.")

    def _clear(self, tab):
        for widget in self.frames[tab].winfo_children():
            widget.destroy()

    def _figure(self, tab, fig):
        self._clear(tab)
        fig.tight_layout()
        canvas = FigureCanvasTkAgg(fig, master=self.frames[tab])
        canvas.draw()
        canvas.get_tk_widget().pack(fill="both", expand=True)

    def _tree(self, parent, df, height=12):
        tree = ttk.Treeview(parent, columns=list(df.columns), show="headings", height=height)
        for col in df.columns:
            tree.heading(col, text=col)
            tree.column(col, width=155, anchor="center")
        for _, row in df.iterrows():
            values = []
            for value in row:
                if isinstance(value, (float, np.floating)):
                    values.append("" if np.isnan(value) else f"{value:.7g}")
                else:
                    values.append(value)
            tree.insert("", "end", values=values)
        tree.pack(fill="both", expand=True, padx=8, pady=8)
        return tree

    def render(self, p):
        for tab in self.frames:
            self._clear(tab)
        self._tree(self.frames["Resumen"], self.tables["Metricas"], height=8)

        fig = Figure(figsize=(9, 5))
        ax = fig.add_subplot(111)
        for method, res in self.results.items():
            ax.plot(res["tiempo"]/60, res["T_centro"], label=method, linewidth=2)
        ax.set_title("Comparación de temperatura central vs. tiempo")
        ax.set_xlabel("Tiempo (min)")
        ax.set_ylabel("Temperatura en el centro (°C)")
        ax.set_xticks(np.arange(0, p[4]/60 + 0.1, 2))
        ax.grid(True, alpha=0.3)
        ax.legend()
        self._figure("Temperatura central", fig)

        fig = Figure(figsize=(9, 5))
        ax = fig.add_subplot(111)
        for method, res in self.results.items():
            if method == "Crank-Nicolson":
                for tmin in np.arange(0, p[4]/60 + 0.1, 2):
                    idx = np.abs(res["tiempo"] - tmin*60).argmin()
                    ax.plot(res["x"]*1000, res["perfiles"][idx], label=f"{tmin:g} min")
        ax.set_title("Perfiles espaciales — Crank-Nicolson")
        ax.set_xlabel("Posición en el espesor (mm)")
        ax.set_ylabel("Temperatura (°C)")
        ax.grid(True, alpha=0.3)
        ax.legend(ncol=3)
        self._figure("Perfiles espaciales", fig)

        fig = Figure(figsize=(11, 5))
        for i, tmin in enumerate([2.0, 4.0, 6.0], start=1):
            ax = fig.add_subplot(1, 3, i)
            for method, (xmm, error) in self.error_profiles[tmin].items():
                ax.plot(xmm, error, marker="o", markersize=2, label=method)
            ax.set_title(f"Error espacial a {tmin:g} min")
            ax.set_xlabel("Posición (mm)")
            ax.set_ylabel("Error (°C)")
            ax.grid(True, alpha=0.3)
            if i == 1:
                ax.legend(fontsize=7)
        self._figure("Errores transitorios", fig)

        self._tree(self.frames["Estabilidad"], self.tables["Estabilidad"], height=15)
        fig = Figure(figsize=(8, 5))
        df = self.tables["Refinamiento_espacial"]
        ax = fig.add_subplot(111)
        ax.loglog(df["Delta x (m)"], df["RMSE (°C)"], "o-")
        ax.set_title("Error por refinamiento de malla espacial")
        ax.set_xlabel("Delta x (m)")
        ax.set_ylabel("RMSE frente a referencia (°C)")
        ax.grid(True, which="both", alpha=0.3)
        self._figure("Refinamiento espacial", fig)

        parent = self.frames["Refinamiento temporal"]
        self._tree(parent, self.tables["Refinamiento_temporal"], height=5)
        fig = Figure(figsize=(8, 4))
        dft = self.tables["Refinamiento_temporal"]
        ax = fig.add_subplot(111)
        ax.loglog(dft["Delta t (s)"], dft["RMSE (°C)"], "o-")
        ax.set_title("Error por refinamiento del paso temporal")
        ax.set_xlabel("Delta t (s)")
        ax.set_ylabel("RMSE frente a referencia (°C)")
        ax.grid(True, which="both", alpha=0.3)
        canvas = FigureCanvasTkAgg(fig, master=parent)
        canvas.draw()
        canvas.get_tk_widget().pack(fill="both", expand=True)

        recommendations = (
            "RECOMENDACIONES TÉCNICAS DEL NOTEBOOK\n\n"
            "1. CRANK-NICOLSON: recomendado cuando se requiere precisión en el perfil de enfriamiento. "
            "Tiene error de truncamiento de segundo orden en espacio y tiempo y es incondicionalmente estable.\n\n"
            "2. IMPLÍCITO: adecuado para simulaciones de largo plazo o mallas densas cuando se prioriza robustez. "
            "Es incondicionalmente estable, aunque su precisión temporal es de primer orden.\n\n"
            "3. EXPLÍCITO: útil para prototipos sencillos y pasos temporales pequeños. Es sencillo y rápido por paso, "
            "pero exige cumplir r <= 0.5; al refinar la malla puede requerir muchos pasos.\n\n"
            "Condición de frontera: temperatura fija Ts en ambas superficies de la pulpa."
        )
        ttk.Label(self.frames["Recomendaciones"], text=recommendations, justify="left",
                  wraplength=1000, font=("Segoe UI", 11)).pack(anchor="nw", padx=18, pady=18)

    def export(self):
        if not self.tables:
            return
        path = filedialog.asksaveasfilename(
            defaultextension=".xlsx", initialfile="Resultados_Grupo8_Enfriamiento_Mango.xlsx",
            filetypes=[("Libro de Excel", "*.xlsx")])
        if not path:
            return
        try:
            with pd.ExcelWriter(path, engine="openpyxl") as writer:
                for name, df in self.tables.items():
                    df.to_excel(writer, sheet_name=name[:31], index=False)
                params = self.get_params()
                labels = ["L (m)", "T0 (°C)", "Ts (°C)", "alpha (m²/s)", "Tiempo final (s)", "Nx", "dt solicitado (s)"]
                pd.DataFrame({"Parámetro": labels, "Valor": params}).to_excel(
                    writer, sheet_name="Parametros", index=False)
            messagebox.showinfo("Exportación", "Los resultados se exportaron correctamente a Excel.")
        except Exception as exc:
            messagebox.showerror("Error al exportar", str(exc))

if __name__ == "__main__":
    MangoApp().mainloop()
