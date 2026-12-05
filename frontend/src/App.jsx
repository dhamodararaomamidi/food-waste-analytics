import { useEffect, useState } from "react";
import {
  Area,
  AreaChart,
  Bar,
  BarChart,
  CartesianGrid,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";

const inr = new Intl.NumberFormat("en-IN", {
  style: "currency",
  currency: "INR",
  maximumFractionDigits: 0,
});
const plates = new Intl.NumberFormat("en-IN", { maximumFractionDigits: 1 });

function money(value) {
  return inr.format(value || 0);
}
function count(value) {
  return plates.format(value || 0);
}
function pretty(iso) {
  if (!iso) return "";
  return new Date(`${iso}T00:00:00`).toLocaleDateString("en-IN", {
    day: "numeric",
    month: "short",
    year: "numeric",
  });
}

async function getJson(path) {
  const response = await fetch(path);
  if (!response.ok) {
    const body = await response.json().catch(() => ({}));
    const detail = Array.isArray(body.detail)
      ? body.detail.map((item) => item.msg || JSON.stringify(item)).join("; ")
      : body.detail;
    throw new Error(detail || `Request failed (${response.status})`);
  }
  return response.json();
}

function Mark() {
  return (
    <div className="mark" aria-hidden="true">
      <svg viewBox="0 0 32 32">
        <circle cx="16" cy="16" r="11" fill="none" stroke="currentColor" strokeWidth="2" />
        <circle cx="16" cy="16" r="4.5" fill="currentColor" />
      </svg>
    </div>
  );
}

export default function App() {
  const [days, setDays] = useState(30);
  const [meal, setMeal] = useState("All");
  const [visitorInput, setVisitorInput] = useState("");
  const [appliedVisitors, setAppliedVisitors] = useState("");
  const [overview, setOverview] = useState(null);
  const [consumption, setConsumption] = useState(null);
  const [wastage, setWastage] = useState(null);
  const [plan, setPlan] = useState(null);
  const [model, setModel] = useState(null);
  const [error, setError] = useState("");
  const [planError, setPlanError] = useState("");
  const [loading, setLoading] = useState(true);

  useEffect(() => {
    let ignore = false;
    setLoading(true);
    const query = `days=${days}&meal=${encodeURIComponent(meal)}`;
    Promise.all([
      getJson(`/api/overview?${query}`),
      getJson(`/api/consumption?${query}`),
      getJson(`/api/wastage?${query}`),
    ])
      .then(([nextOverview, nextConsumption, nextWastage]) => {
        if (ignore) return;
        setOverview(nextOverview);
        setConsumption(nextConsumption);
        setWastage(nextWastage);
        setError("");
      })
      .catch((err) => {
        if (!ignore) setError(err.message);
      })
      .finally(() => {
        if (!ignore) setLoading(false);
      });
    return () => {
      ignore = true;
    };
  }, [days, meal]);

  useEffect(() => {
    let ignore = false;
    const query = new URLSearchParams({ meal });
    if (appliedVisitors) query.set("visitors", appliedVisitors);
    getJson(`/api/predict?${query}`)
      .then((next) => {
        if (!ignore) {
          setPlan(next);
          setPlanError("");
        }
      })
      .catch((err) => {
        if (!ignore) setPlanError(err.message);
      });
    return () => {
      ignore = true;
    };
  }, [meal, appliedVisitors]);

  useEffect(() => {
    let ignore = false;
    getJson("/api/model")
      .then((next) => {
        if (!ignore) setModel(next);
      })
      .catch((err) => {
        if (!ignore) setError(err.message);
      });
    return () => {
      ignore = true;
    };
  }, []);

  const maxImportance = model?.importance?.[0]?.importance || 1;

  return (
    <div className="app">
      <header className="hero">
        <div>
          <div className="brand">
            <Mark />
            <div>
              <p className="eyebrow">Campus dining</p>
              <h1>PlateWise</h1>
            </div>
          </div>
          <p className="lede">
            Historical preparation, footfall, and orders feed a random forest that estimates tomorrow’s demand and a leaner cook quantity for each dish.
          </p>
        </div>
        <nav>
          <a href="#consumption">Consumption</a>
          <a href="#wastage">Wastage</a>
          <a href="#plan">Tomorrow</a>
          <a href="#cost">Cost</a>
          <a href="#model">Model</a>
        </nav>
      </header>

      <div className="toolbar">
        <div className="pills" role="group" aria-label="History window">
          {[
            [7, "7 days"],
            [30, "30 days"],
            [90, "90 days"],
            [0, "Full history"],
          ].map(([value, label]) => (
            <button key={value} className={days === value ? "active" : ""} onClick={() => setDays(value)}>
              {label}
            </button>
          ))}
        </div>
        <div className="pills" role="group" aria-label="Meal">
          {["All", "Breakfast", "Lunch", "Snacks"].map((value) => (
            <button key={value} className={meal === value ? "active" : ""} onClick={() => setMeal(value)}>
              {value}
            </button>
          ))}
        </div>
      </div>

      {error && <p className="banner">{error}. Start the API on port 8000, then refresh.</p>}
      {loading && !overview && <p className="status">Loading canteen history…</p>}

      {overview && (
        <section className="kpis" aria-label="Summary">
          <article className="kpi">
            <span>Served</span>
            <strong>{count(overview.consumed)}</strong>
            <em>{overview.spanDays} days</em>
          </article>
          <article className="kpi">
            <span>Ordered</span>
            <strong>{count(overview.orders)}</strong>
            <em>{count(overview.unmet)} unmet</em>
          </article>
          <article className="kpi waste">
            <span>Wasted</span>
            <strong>{count(overview.wasted)}</strong>
            <em>{overview.wastePct}% of plates cooked</em>
          </article>
          <article className="kpi waste">
            <span>Waste cost</span>
            <strong>{money(overview.wasteCost)}</strong>
            <em>{money(overview.avgDailyWasteCost)} / day</em>
          </article>
          <article className="kpi">
            <span>Procurement</span>
            <strong>{money(overview.procurementCost)}</strong>
            <em>{pretty(overview.from)} – {pretty(overview.to)}</em>
          </article>
          <article className="kpi save">
            <span>Held-out savings</span>
            <strong>{model ? money(model.backtest.savings) : "—"}</strong>
            <em>{model ? `${model.backtest.savingsPct}% less waste cost` : "Checking model"}</em>
          </article>
        </section>
      )}

      <section className="section" id="consumption">
        <h2>Consumption</h2>
        <div className="grid-charts">
          <article className="chart-card">
            <h3>Plates served and leftover</h3>
            <p className="hint">Stacked areas sum to what the kitchen cooked each day.</p>
            <ResponsiveContainer width="100%" height={300}>
              <AreaChart data={consumption?.daily || []}>
                <CartesianGrid stroke="#e6dfd2" vertical={false} />
                <XAxis dataKey="date" tickFormatter={(value) => value.slice(5)} minTickGap={28} tick={{ fill: "#6f675e", fontSize: 12 }} />
                <YAxis tick={{ fill: "#6f675e", fontSize: 12 }} width={48} />
                <Tooltip formatter={(value, name) => [count(value), name]} labelFormatter={pretty} />
                <Area type="monotone" name="Served" dataKey="consumed" stackId="1" stroke="#1f6b4a" fill="#1f6b4a" fillOpacity={0.85} />
                <Area type="monotone" name="Wasted" dataKey="wasted" stackId="1" stroke="#c45c26" fill="#c45c26" fillOpacity={0.8} />
              </AreaChart>
            </ResponsiveContainer>
          </article>
          <article className="panel">
            <h3>Most ordered dishes</h3>
            <p className="hint">By plates served in this window.</p>
            <div className="lists">
              {(overview?.popular || []).map((item, index) => (
                <div className="rank" key={item.item}>
                  <span>{index + 1}</span>
                  <div>
                    <b>{item.item}</b>
                    <small>{item.meal}</small>
                  </div>
                  <b>{count(item.consumed)}</b>
                </div>
              ))}
            </div>
          </article>
        </div>
      </section>

      <section className="section" id="wastage">
        <h2>Wastage</h2>
        <div className="grid-2">
          <article className="chart-card">
            <h3>Waste percent by dish</h3>
            <p className="hint">Share of cooked plates that were not served.</p>
            <ResponsiveContainer width="100%" height={320}>
              <BarChart data={[...(wastage?.items || [])].sort((a, b) => b.wastePct - a.wastePct)} layout="vertical" margin={{ left: 24 }}>
                <CartesianGrid stroke="#e6dfd2" horizontal={false} />
                <XAxis type="number" unit="%" tick={{ fill: "#6f675e", fontSize: 12 }} />
                <YAxis type="category" dataKey="item" width={130} tick={{ fill: "#1c1915", fontSize: 12 }} />
                <Tooltip formatter={(value, name) => [name === "wastePct" ? `${value}%` : money(value), name === "wastePct" ? "Waste" : "Waste cost"]} />
                <Bar dataKey="wastePct" fill="#c45c26" radius={[0, 6, 6, 0]} />
              </BarChart>
            </ResponsiveContainer>
          </article>
          <article className="panel">
            <h3>Highest waste cost</h3>
            <p className="hint">Rupees thrown away, not just leftover plates.</p>
            <div className="lists">
              {(overview?.mostWasted || []).map((item) => (
                <div className="rank" key={item.item}>
                  <span />
                  <div>
                    <b>{item.item}</b>
                    <small>{item.wastePct}% wasted · {item.meal}</small>
                  </div>
                  <b>{money(item.wasteCost)}</b>
                </div>
              ))}
            </div>
          </article>
        </div>
      </section>

      <section className="section" id="plan">
        <div className="plan-head">
          <div>
            <h2>Tomorrow’s plan</h2>
            <p className="hint">
              {plan
                ? `${plan.dayName}, ${pretty(plan.date)}. Visitor estimate uses the last eight matching ${plan.dayName}s${plan.isHoliday ? ", adjusted for a holiday" : ""}.`
                : "Forecast is loading."}
            </p>
          </div>
          <form
            className="visitor"
            onSubmit={(event) => {
              event.preventDefault();
              setAppliedVisitors(visitorInput.trim());
            }}
          >
            <label>
              Expected visitors
              <input
                inputMode="numeric"
                placeholder={plan ? String(plan.estimatedVisitors) : "Auto"}
                value={visitorInput}
                onChange={(event) => setVisitorInput(event.target.value)}
              />
            </label>
            <button type="submit">Update plan</button>
          </form>
        </div>
        {planError && <p className="banner">{planError}</p>}
        {plan && (
          <>
            <div className="totals">
              <div className="total">
                <span>Predicted demand</span>
                <strong>{count(plan.totals.predictedDemand)}</strong>
              </div>
              <div className="total">
                <span>Cook this</span>
                <strong>{count(plan.totals.recommendedQty)}</strong>
              </div>
              <div className="total">
                <span>Usual cook</span>
                <strong>{count(plan.totals.usualPrep)}</strong>
              </div>
              <div className="total save">
                <span>Expected leftover saving</span>
                <strong>{money(plan.totals.savings)}</strong>
              </div>
            </div>
            <div className="table-wrap">
              <table>
                <caption className="hint">Recommended preparation for {pretty(plan.date)} with {count(plan.visitors)} visitors.</caption>
                <thead>
                  <tr>
                    <th>Item</th>
                    <th>Meal</th>
                    <th className="num">Forecast</th>
                    <th className="num">Cook</th>
                    <th className="num">Usual</th>
                    <th className="num">Change</th>
                    <th className="num">Usual waste</th>
                    <th className="num">Leftover cost</th>
                  </tr>
                </thead>
                <tbody>
                  {plan.items.map((row) => {
                    const delta = row.usualPrep - row.recommendedQty;
                    return (
                      <tr key={row.item}>
                        <td>{row.item}</td>
                        <td><span className="meal-tag">{row.meal}</span></td>
                        <td className="num">{count(row.predictedDemand)}</td>
                        <td className="num">{count(row.recommendedQty)}</td>
                        <td className="num">{count(row.usualPrep)}</td>
                        <td className={`num ${delta >= 0 ? "fewer" : "more"}`}>
                          {delta === 0 ? "Same" : delta > 0 ? `${count(delta)} fewer` : `${count(-delta)} more`}
                        </td>
                        <td className="num">{row.usualWastePct}%</td>
                        <td className="num">{money(row.wasteCostIfRecommended)}</td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>
          </>
        )}
      </section>

      <section className="section" id="cost">
        <h2>Cost</h2>
        {model && (
          <article className="callout">
            <h3>What the held-out days say</h3>
            <p>
              From {pretty(model.backtest.from)} to {pretty(model.backtest.to)}, cooking the recommended quantity would have wasted {money(model.backtest.recommendedWasteCost)} instead of {money(model.backtest.historicalWasteCost)} ({model.backtest.savingsPct}% less). Waste fell from {model.backtest.historicalWastePct}% of plates to {model.backtest.recommendedWastePct}%. Unmet orders moved from {count(model.backtest.historicalUnmet)} to {count(model.backtest.recommendedUnmet)} plates.
            </p>
          </article>
        )}
        <div className="stats">
          <article className="stat">
            <span>Food purchased</span>
            <strong>{overview ? money(overview.procurementCost) : "—"}</strong>
          </article>
          <article className="stat">
            <span>Cost of waste</span>
            <strong>{overview ? money(overview.wasteCost) : "—"}</strong>
          </article>
          <article className="stat">
            <span>Waste percent</span>
            <strong>{overview ? `${overview.wastePct}%` : "—"}</strong>
          </article>
        </div>
        <article className="chart-card">
          <h3>Waste cost by category</h3>
          <ResponsiveContainer width="100%" height={260}>
            <BarChart data={wastage?.byCategory || []}>
              <CartesianGrid stroke="#e6dfd2" vertical={false} />
              <XAxis dataKey="category" tick={{ fill: "#1c1915", fontSize: 12 }} />
              <YAxis tick={{ fill: "#6f675e", fontSize: 12 }} width={56} />
              <Tooltip formatter={(value) => money(value)} />
              <Bar dataKey="wasteCost" name="Waste cost" fill="#1f6b4a" radius={[6, 6, 0, 0]} />
            </BarChart>
          </ResponsiveContainer>
        </article>
      </section>

      <section className="section" id="model">
        <h2>Model</h2>
        <p className="hint">
          Random forest regressor. {model ? `Held-out MAE ${model.metrics.mae} plates, RMSE ${model.metrics.rmse}, R² ${model.metrics.r2}.` : ""} Cook quantity adds half of each dish’s typical absolute error on top of the forecast.
        </p>
        {model && (
          <>
            <ul className="importance">
              {model.importance.slice(0, 6).map((feature) => (
                <li key={feature.feature}>
                  <span>{feature.label}</span>
                  <b>{Math.round(feature.importance * 1000) / 10}</b>
                  <div className="bar"><i style={{ width: `${(feature.importance / maxImportance) * 100}%` }} /></div>
                </li>
              ))}
            </ul>
            <div className="model-grid">
              {model.charts.map((src) => (
                <article className="model-card" key={src}>
                  <img src={src} alt="Model diagnostic chart" />
                </article>
              ))}
            </div>
          </>
        )}
      </section>

      <footer>
        History is a seeded campus canteen sample from 10 Apr 2026 through 4 Dec 2026. Retrain with <code>python train.py</code> after replacing the CSV.
      </footer>
    </div>
  );
}
