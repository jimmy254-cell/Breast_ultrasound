import { useState, useEffect } from "react";
import {
  LineChart, Line, XAxis, YAxis, CartesianGrid, Tooltip, Legend,
  BarChart, Bar, Cell, ResponsiveContainer,
} from "recharts";
import {
  Activity, Database, Layers, ImageIcon, BarChart2,
  ChevronLeft, ChevronRight, RefreshCw, TrendingUp, AlertCircle,
} from "lucide-react";

const API = "http://localhost:8000";

const C = {
  bg:      "#0b0f1a",
  panel:   "#111827",
  border:  "#1f2937",
  accent:  "#10b981",
  accent2: "#3b82f6",
  warn:    "#f59e0b",
  muted:   "#6b7280",
  text:    "#f1f5f9",
  subtext: "#94a3b8",
  red:     "#ef4444",
};

const fmt = (n, d = 4) => (typeof n === "number" ? n.toFixed(d) : "—");

function useWidth() {
  const [w, setW] = useState(window.innerWidth);
  useEffect(() => {
    const fn = () => setW(window.innerWidth);
    window.addEventListener("resize", fn);
    return () => window.removeEventListener("resize", fn);
  }, []);
  return w;
}

function useApi(endpoint) {
  const [data,    setData]    = useState(null);
  const [loading, setLoading] = useState(true);
  const [error,   setError]   = useState(null);

  useEffect(() => {
    let cancelled = false;
    setLoading(true); setError(null);
    fetch(`${API}${endpoint}`)
      .then(r => { if (!r.ok) throw new Error(`${r.status}`); return r.json(); })
      .then(d => { if (!cancelled) { setData(d); setLoading(false); } })
      .catch(e => { if (!cancelled) { setError(e.message); setLoading(false); } });
    return () => { cancelled = true; };
  }, [endpoint]);

  return { data, loading, error };
}

function StatusDot({ ok }) {
  return (
    <span style={{
      display:"inline-block", width:8, height:8, borderRadius:"50%", marginRight:6,
      background: ok ? C.accent : C.red,
      boxShadow: ok ? `0 0 6px ${C.accent}` : `0 0 6px ${C.red}`,
    }}/>
  );
}

function Panel({ title, icon: Icon, children, style={} }) {
  return (
    <div style={{
      background: C.panel,
      border: `1px solid ${C.border}`,
      borderRadius: 12,
      padding: "20px 20px",
      minWidth: 0,
      boxSizing: "border-box",
      ...style,
    }}>
      {title && (
        <div style={{
          display:"flex", alignItems:"center", gap:8, marginBottom:18,
          color:C.subtext, fontSize:11, textTransform:"uppercase",
          letterSpacing:"0.09em", fontWeight:600,
        }}>
          {Icon && <Icon size={13}/>}{title}
        </div>
      )}
      {children}
    </div>
  );
}

function StatCard({ label, value, sub, color=C.accent }) {
  return (
    <div style={{
      background: C.bg, border:`1px solid ${C.border}`, borderRadius:10,
      padding:"14px 16px", flex:"1 1 100px", minWidth:0, boxSizing:"border-box",
    }}>
      <div style={{ fontSize:10, color:C.subtext, marginBottom:6, textTransform:"uppercase",
                    letterSpacing:"0.08em" }}>{label}</div>
      <div style={{ fontSize:24, fontWeight:700, color,
                    fontVariantNumeric:"tabular-nums",
                    whiteSpace:"nowrap", overflow:"hidden", textOverflow:"ellipsis" }}>{value}</div>
      {sub && <div style={{ fontSize:11, color:C.muted, marginTop:4 }}>{sub}</div>}
    </div>
  );
}

function Spinner() {
  return (
    <div style={{ display:"flex", alignItems:"center", gap:8, color:C.muted,
                  fontSize:13, padding:"12px 0" }}>
      <RefreshCw size={14} style={{ animation:"spin 1s linear infinite" }}/>
      Loading…
      <style>{`@keyframes spin{to{transform:rotate(360deg)}}`}</style>
    </div>
  );
}

function ErrMsg({ msg }) {
  const isConn = !msg || msg.includes("fetch") || msg === "Failed to fetch" || msg.includes("NetworkError");
  return (
    <div style={{
      display:"flex", alignItems:"flex-start", gap:8, fontSize:12,
      color: isConn ? C.warn : C.red,
      background: isConn ? `${C.warn}15` : `${C.red}15`,
      borderRadius:8, padding:"10px 14px",
      border:`1px solid ${isConn ? C.warn : C.red}44`,
    }}>
      <AlertCircle size={14} style={{ marginTop:1, flexShrink:0 }}/>
      {isConn
        ? <span>API offline. Run: <code style={{ color:C.accent }}>uvicorn dashboard_api:app --reload --port 8000</code></span>
        : <span>{msg}</span>
      }
    </div>
  );
}

function DatasetPanel() {
  const { data, loading, error } = useApi("/dataset-summary");
  return (
    <Panel title="Dataset & Checkpoints" icon={Database}>
      {loading && <Spinner/>}
      {error   && <ErrMsg msg={error}/>}
      {data && (
        <div style={{ display:"flex", gap:12, flexWrap:"wrap" }}>
          {["train","val","test"].map(s => (
            <div key={s} style={{
              flex:"1 1 80px", textAlign:"center", background:C.bg,
              borderRadius:8, padding:"12px 8px", border:`1px solid ${C.border}`, minWidth:0,
            }}>
              <div style={{ fontSize:10, color:C.subtext, textTransform:"uppercase",
                            letterSpacing:"0.08em", marginBottom:6 }}>{s}</div>
              <div style={{ fontSize:26, fontWeight:700, color:C.accent }}>{data.splits[s]?.images ?? 0}</div>
              <div style={{ fontSize:10, color:C.muted }}>samples</div>
            </div>
          ))}
          <div style={{
            flex:"2 1 200px", background:C.bg, borderRadius:8,
            padding:"12px 16px", border:`1px solid ${C.border}`, minWidth:0,
          }}>
            <div style={{ fontSize:10, color:C.subtext, textTransform:"uppercase",
                          letterSpacing:"0.08em", marginBottom:10 }}>Checkpoints</div>
            {Object.entries(data.checkpoints).map(([k,v]) => (
              <div key={k} style={{ display:"flex", alignItems:"center", gap:6,
                                    marginBottom:6, flexWrap:"wrap" }}>
                <StatusDot ok={v}/>
                <span style={{ fontSize:12, color:C.text, fontFamily:"monospace",
                               overflow:"hidden", textOverflow:"ellipsis",
                               whiteSpace:"nowrap", maxWidth:"60%" }}>{k}.pth</span>
                <span style={{ fontSize:11, color:v?C.accent:C.red, marginLeft:"auto" }}>
                  {v?"found":"missing"}
                </span>
              </div>
            ))}
            <div style={{ marginTop:10, paddingTop:10, borderTop:`1px solid ${C.border}`,
                          fontSize:11, color:C.subtext, wordBreak:"break-word" }}>
              {data.predictions} prediction files in <code style={{ color:C.accent }}>results/</code>
            </div>
          </div>
        </div>
      )}
    </Panel>
  );
}

function LossPanel() {
  const { data, loading, error } = useApi("/training-history");
  return (
    <Panel title="Training History" icon={TrendingUp}>
      {loading && <Spinner/>}
      {error   && <ErrMsg msg={error}/>}
      {data && data.epochs.length === 0 && (
        <div style={{ color:C.subtext, fontSize:13, lineHeight:1.8 }}>
          <AlertCircle size={13} style={{ marginRight:6, verticalAlign:"middle" }}/>
          No training log found. Add the logging patch to{" "}
          <code style={{ color:C.accent }}>train_unet.py</code>, then re-run training.
        </div>
      )}
      {data && data.epochs.length > 0 && (
        <>
          <ResponsiveContainer width="100%" height={200}>
            <LineChart data={data.epochs} margin={{ top:5, right:16, left:-10, bottom:5 }}>
              <CartesianGrid stroke={C.border} strokeDasharray="3 3"/>
              <XAxis dataKey="epoch" stroke={C.muted} tick={{ fontSize:10, fill:C.muted }}/>
              <YAxis stroke={C.muted} tick={{ fontSize:10, fill:C.muted }}/>
              <Tooltip contentStyle={{ background:C.panel, border:`1px solid ${C.border}`,
                                       borderRadius:8, fontSize:12 }}
                       labelStyle={{ color:C.subtext }}/>
              <Legend wrapperStyle={{ fontSize:12 }}/>
              <Line type="monotone" dataKey="train_loss" stroke={C.accent}
                    strokeWidth={2} dot={false} name="Train loss"/>
              <Line type="monotone" dataKey="val_loss" stroke={C.accent2}
                    strokeWidth={2} dot={false} name="Val loss" strokeDasharray="5 5"/>
            </LineChart>
          </ResponsiveContainer>
          <div style={{ display:"flex", gap:16, marginTop:12, fontSize:12,
                        color:C.subtext, flexWrap:"wrap" }}>
            <span>Epochs: <b style={{ color:C.text }}>{data.epochs.length}</b></span>
            <span>Best val: <b style={{ color:C.accent }}>
              {fmt(Math.min(...data.epochs.map(e=>e.val_loss)),5)}
            </b></span>
            <span>Final val: <b style={{ color:C.text }}>
              {fmt(data.epochs.at(-1)?.val_loss,5)}
            </b></span>
          </div>
        </>
      )}
    </Panel>
  );
}

function DiceHistogram() {
  const { data, loading } = useApi("/dice-distribution");
  if (loading || !data) return null;
  const chartData = data.counts.map((c,i) => ({
    range: `${data.bins[i].toFixed(1)}`,
    count: c,
    fill: data.bins[i] >= 0.7 ? C.accent : data.bins[i] >= 0.4 ? C.warn : C.red,
  }));
  return (
    <>
      <div style={{ fontSize:10, color:C.subtext, textTransform:"uppercase",
                    letterSpacing:"0.08em", marginBottom:10 }}>Dice distribution</div>
      <ResponsiveContainer width="100%" height={130}>
        <BarChart data={chartData} margin={{ top:0, right:10, left:-10, bottom:16 }}>
          <CartesianGrid stroke={C.border} strokeDasharray="3 3" vertical={false}/>
          <XAxis dataKey="range" tick={{ fontSize:10, fill:C.muted }} angle={-30} textAnchor="end"/>
          <YAxis tick={{ fontSize:10, fill:C.muted }}/>
          <Tooltip contentStyle={{ background:C.panel, border:`1px solid ${C.border}`,
                                   borderRadius:8, fontSize:12 }}/>
          <Bar dataKey="count" radius={[4,4,0,0]}>
            {chartData.map((e,i) => <Cell key={i} fill={e.fill}/>)}
          </Bar>
        </BarChart>
      </ResponsiveContainer>
    </>
  );
}

function MetricsPanel() {
  const { data, loading, error } = useApi("/metrics");
  return (
    <Panel title="Test-Set Metrics" icon={BarChart2}>
      {loading && <Spinner/>}
      {error   && <ErrMsg msg={error}/>}
      {data && (
        <>
          <div style={{ display:"flex", gap:10, flexWrap:"wrap", marginBottom:20 }}>
            <StatCard label="Dice mean"   value={fmt(data.aggregate.dice_mean)}
                      sub={`σ = ${fmt(data.aggregate.dice_std)}`} color={C.accent}/>
            <StatCard label="Dice median" value={fmt(data.aggregate.dice_median)}
                      sub="50th pct"      color={C.accent}/>
            <StatCard label="IoU mean"    value={fmt(data.aggregate.iou_mean)}
                      sub={`σ = ${fmt(data.aggregate.iou_std)}`}  color={C.accent2}/>
            <StatCard label="n images"    value={data.aggregate.n}
                      sub="test split"    color={C.muted}/>
          </div>
          <DiceHistogram/>
        </>
      )}
    </Panel>
  );
}


function DiceBar({ value, color }) {
  return (
    <div style={{ display:"flex", alignItems:"center", gap:6 }}>
      <div style={{ flex:1, height:4, background:C.border, borderRadius:2,
                    position:"relative", minWidth:40 }}>
        <div style={{
          position:"absolute", left:0, top:0, bottom:0, borderRadius:2,
          width:`${value*100}%`, background:color, transition:"width 0.3s",
        }}/>
      </div>
      <span style={{ color, fontVariantNumeric:"tabular-nums",
                     minWidth:42, fontSize:12, flexShrink:0 }}>
        {fmt(value)}
      </span>
    </div>
  );
}

function MetricsTable({ wide }) {
  const { data, loading, error } = useApi("/metrics");
  const [sort, setSort] = useState("dice_asc");
  const sorted = data?.per_image ? [...data.per_image].sort((a,b)=>{
    if(sort==="dice_asc")  return a.dice-b.dice;
    if(sort==="dice_desc") return b.dice-a.dice;
    if(sort==="iou_asc")   return a.iou-b.iou;
    return b.iou-a.iou;
  }) : [];
  return (
    <Panel title="Per-Image Scores" icon={Layers}>
      {loading && <Spinner/>}
      {error   && <ErrMsg msg={error}/>}
      {data && (
        <>
          <div style={{ display:"flex", gap:6, marginBottom:12, flexWrap:"wrap" }}>
            {[["dice_desc","Dice ↓"],["dice_asc","Dice ↑"],["iou_desc","IoU ↓"],["iou_asc","IoU ↑"]].map(([k,l])=>(
              <button key={k} onClick={()=>setSort(k)} style={{
                background:sort===k?C.accent:C.bg, color:sort===k?"#fff":C.subtext,
                border:`1px solid ${C.border}`, borderRadius:6,
                padding:"4px 10px", fontSize:11, cursor:"pointer",
              }}>{l}</button>
            ))}
          </div>
          <div style={{ maxHeight:300, overflowY:"auto", overflowX:"auto" }}>
            <table style={{ width:"100%", borderCollapse:"collapse",
                            fontSize:12, minWidth:420 }}>
              <thead>
                <tr style={{ borderBottom:`1px solid ${C.border}` }}>
                  {["#","Filename","Dice","IoU","Quality"].map(h=>(
                    <th key={h} style={{
                      textAlign:"left", padding:"6px 8px", color:C.subtext,
                      fontWeight:600, textTransform:"uppercase",
                      fontSize:10, letterSpacing:"0.07em", whiteSpace:"nowrap",
                    }}>{h}</th>
                  ))}
                </tr>
              </thead>
              <tbody>
                {sorted.map((row,i)=>{
                  const q = row.dice>=0.7?{c:C.accent,t:"Good"}
                          : row.dice>=0.4?{c:C.warn,  t:"Fair"}
                          :               {c:C.red,   t:"Low"};
                  return (
                    <tr key={row.filename} style={{
                      borderBottom:`1px solid ${C.border}`,
                      background:i%2===0?"transparent":"rgba(255,255,255,0.02)",
                    }}>
                      <td style={{ padding:"7px 8px", color:C.muted, whiteSpace:"nowrap" }}>{i+1}</td>
                      <td style={{
                        padding:"7px 8px", color:C.text, fontFamily:"monospace",
                        fontSize:11, maxWidth:160, overflow:"hidden",
                        textOverflow:"ellipsis", whiteSpace:"nowrap",
                      }}>{row.filename}</td>
                      <td style={{ padding:"7px 8px", minWidth:120 }}>
                        <DiceBar value={row.dice} color={q.c}/>
                      </td>
                      <td style={{ padding:"7px 8px", color:C.text, whiteSpace:"nowrap" }}>
                        {fmt(row.iou)}
                      </td>
                      <td style={{ padding:"7px 8px", whiteSpace:"nowrap" }}>
                        <span style={{
                          background:`${q.c}22`, color:q.c, borderRadius:4,
                          padding:"2px 8px", fontSize:10, fontWeight:600,
                        }}>{q.t}</span>
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        </>
      )}
    </Panel>
  );
}

function ImageViewer() {
  const { data: listData } = useApi("/test-images?limit=100");
  const [idx,    setIdx]    = useState(0);
  const [view,   setView]   = useState("overlay");
  const [imgSrc, setImgSrc] = useState(null);
  const [busy,   setBusy]   = useState(false);

  const files   = listData?.filenames ?? [];
  const current = files[idx] ?? null;

  useEffect(()=>{
    if (!current) return;
    setBusy(true); setImgSrc(null);
    const ep = view==="original" ? `/image/${current}`
             : view==="pred"     ? `/mask/${current}?kind=pred`
             : view==="gt"       ? `/mask/${current}?kind=gt`
             :                     `/overlay/${current}`;
    fetch(`${API}${ep}`)
      .then(r=>r.json())
      .then(d=>{ setImgSrc(d.data); setBusy(false); })
      .catch(()=>{ setBusy(false); });
  }, [current, view]);

  const tabs = [
    {k:"original",l:"Original"},
    {k:"gt",      l:"GT Mask"},
    {k:"pred",    l:"Prediction"},
    {k:"overlay", l:"Overlay"},
  ];

  return (
    <Panel title="Image Viewer" icon={ImageIcon}>
      {files.length===0 ? (
        <div style={{ color:C.subtext, fontSize:13 }}>
          No test images found. Run preprocessing.py first.
        </div>
      ) : (
        <>
          <div style={{ display:"flex", alignItems:"center", gap:10,
                        marginBottom:14, flexWrap:"wrap" }}>
            <div style={{
              display:"flex", gap:3, background:C.bg, borderRadius:8,
              padding:3, border:`1px solid ${C.border}`, flexWrap:"wrap",
            }}>
              {tabs.map(t=>(
                <button key={t.k} onClick={()=>setView(t.k)} style={{
                  background:view===t.k?C.accent:"transparent",
                  color:view===t.k?"#fff":C.subtext,
                  border:"none", borderRadius:6, padding:"5px 12px",
                  fontSize:12, cursor:"pointer", fontWeight:500,
                  transition:"all 0.15s", whiteSpace:"nowrap",
                }}>{t.l}</button>
              ))}
            </div>
            <div style={{ display:"flex", alignItems:"center", gap:8, marginLeft:"auto" }}>
              <button onClick={()=>setIdx(i=>Math.max(0,i-1))} disabled={idx===0}
                style={{ background:C.bg, border:`1px solid ${C.border}`, borderRadius:6,
                         padding:"5px 9px", color:C.text,
                         cursor:idx===0?"not-allowed":"pointer", opacity:idx===0?0.4:1 }}>
                <ChevronLeft size={14}/>
              </button>
              <span style={{ fontSize:12, color:C.subtext, minWidth:60,
                             textAlign:"center", whiteSpace:"nowrap" }}>
                {idx+1} / {files.length}
              </span>
              <button onClick={()=>setIdx(i=>Math.min(files.length-1,i+1))}
                disabled={idx===files.length-1}
                style={{ background:C.bg, border:`1px solid ${C.border}`, borderRadius:6,
                         padding:"5px 9px", color:C.text,
                         cursor:idx===files.length-1?"not-allowed":"pointer",
                         opacity:idx===files.length-1?0.4:1 }}>
                <ChevronRight size={14}/>
              </button>
            </div>
          </div>

          <div style={{ fontSize:12, color:C.subtext, marginBottom:10,
                        fontFamily:"monospace", overflow:"hidden",
                        textOverflow:"ellipsis", whiteSpace:"nowrap" }}>
            {current}
          </div>

          <div style={{
            background:"#000", borderRadius:8, border:`1px solid ${C.border}`,
            minHeight:260, display:"flex", alignItems:"center",
            justifyContent:"center", position:"relative", overflow:"hidden",
          }}>
            {busy && <div style={{ color:C.muted, fontSize:13 }}>Loading…</div>}
            {!busy && imgSrc && (
              <img src={`data:image/png;base64,${imgSrc}`} alt={view}
                   style={{ maxWidth:"100%", maxHeight:400,
                            objectFit:"contain", display:"block" }}/>
            )}
            {!busy && !imgSrc && (
              <div style={{ color:C.red, fontSize:13, padding:20, textAlign:"center" }}>
                Not available — run <code style={{ color:C.accent }}>inference.py</code> first.
              </div>
            )}
            <div style={{
              position:"absolute", top:10, right:10,
              background:"rgba(0,0,0,0.7)", borderRadius:6,
              padding:"3px 10px", fontSize:11, color:C.accent,
              border:`1px solid ${C.border}`,
            }}>
              {tabs.find(t=>t.k===view)?.l}
            </div>
          </div>
        </>
      )}
    </Panel>
  );
}

function ApiStatus() {
  const [ok, setOk] = useState(null);
  useEffect(()=>{
    fetch(`${API}/health`).then(r=>setOk(r.ok)).catch(()=>setOk(false));
  },[]);
  return (
    <div style={{
      marginLeft:"auto", display:"flex", alignItems:"center", gap:6,
      fontSize:11, whiteSpace:"nowrap", flexShrink:0,
      color:ok===null?C.muted:ok?C.accent:C.red,
      background:ok===null?`${C.muted}15`:ok?`${C.accent}18`:`${C.red}18`,
      border:`1px solid ${ok===null?C.border:ok?`${C.accent}44`:`${C.red}44`}`,
      borderRadius:20, padding:"4px 12px",
    }}>
      <StatusDot ok={ok}/>
      {ok===null?"Checking…":ok?"API connected":"API offline"}
    </div>
  );
}

const TABS = [
  {id:"overview", label:"Overview",  icon:Activity},
  {id:"training", label:"Training",  icon:TrendingUp},
  {id:"metrics",  label:"Metrics",   icon:BarChart2},
  {id:"images",   label:"Images",    icon:ImageIcon},
];

export default function App() {
  const [tab, setTab] = useState("overview");
  const width = useWidth();
  const twoCol = width >= 1100;

  const grid2 = {
    display: "grid",
    gridTemplateColumns: twoCol ? "repeat(2, minmax(0, 1fr))" : "1fr",
    gap: 16,
  };

  return (
    <div style={{
      minHeight:"100vh", background:C.bg, color:C.text,
      fontFamily:"'DM Sans','IBM Plex Sans',system-ui,sans-serif",
      fontSize:14, boxSizing:"border-box",
    }}>
      {/* Header */}
      <div style={{
        borderBottom:`1px solid ${C.border}`, padding:"0 20px",
        display:"flex", alignItems:"center", background:"#0d1220",
        position:"sticky", top:0, zIndex:100, overflowX:"auto",
      }}>
        <div style={{ display:"flex", alignItems:"center", gap:10,
                      marginRight:24, padding:"14px 0", flexShrink:0 }}>
          <div style={{
            width:26, height:26, borderRadius:6, flexShrink:0,
            background:`linear-gradient(135deg,${C.accent},${C.accent2})`,
            display:"flex", alignItems:"center", justifyContent:"center",
          }}>
            <Activity size={14} color="#fff"/>
          </div>
          <div>
            <div style={{ fontSize:13, fontWeight:700, color:C.text, lineHeight:1.2 }}>BUSI U-Net</div>
            <div style={{ fontSize:9, color:C.muted, letterSpacing:"0.07em" }}>SEGMENTATION DASHBOARD</div>
          </div>
        </div>

        {TABS.map(t=>(
          <button key={t.id} onClick={()=>setTab(t.id)} style={{
            display:"flex", alignItems:"center", gap:6,
            padding:"16px 14px", background:"transparent",
            color:tab===t.id?C.accent:C.subtext, border:"none",
            borderBottom:tab===t.id?`2px solid ${C.accent}`:"2px solid transparent",
            cursor:"pointer", fontSize:12, fontWeight:500,
            transition:"all 0.15s", whiteSpace:"nowrap", flexShrink:0,
          }}>
            <t.icon size={13}/>{t.label}
          </button>
        ))}
        <ApiStatus/>
      </div>

      {/* Page content */}
      <div style={{
        padding: "20px 24px",
        maxWidth: "100%", margin:"0 auto", boxSizing:"border-box",
      }}>
        {tab==="overview" && (
          <div style={{ display:"flex", flexDirection:"column", gap:16 }}>
            <DatasetPanel/>
            <div style={grid2}>
              <LossPanel/>
              <MetricsPanel/>
            </div>
          </div>
        )}

        {tab==="training" && <LossPanel/>}

        {tab==="metrics" && (
          <div style={{ display:"flex", flexDirection:"column", gap:16 }}>
            <MetricsPanel/>
            <MetricsTable/>
          </div>
        )}

        {tab==="images" && <ImageViewer/>}
      </div>
    </div>
  );
}