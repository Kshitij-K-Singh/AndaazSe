import { useEffect, useState } from "react";
import {
  ArrowRight,
  ChefHat,
  Clock3,
  CookingPot,
  Languages,
  MessageSquare,
  Play,
  Upload as UploadIcon,
} from "lucide-react";
import { MotionConfig } from "framer-motion";
import { describe, getRecipe } from "./api/client";
import type { Ready, RecordData } from "./api/types";
import { Studio } from "./components/Studio";
import { Failure, Progress, Upload } from "./components/Upload";

function Landing({
  demo,
  children,
}: {
  demo: () => void;
  children: React.ReactNode;
}) {
  return (
    <main className="landing">
      <section className="intro">
        <h1>
          Turn cooking videos into <br />
          <em>visual, timestamped recipes.</em>
        </h1>
        <p>
          Follow every step, see what “thoda sa” means, and ask questions as you
          cook.
        </p>
      </section>
      <div className="actions">
        {children}
        <button
          className="paper demo-card"
          onClick={demo}
          aria-label="Try Demo: Dadi's Gajar Ka Halwa"
        >
          <span className="dish-photo">
            <img
              src="/halwa.webp"
              alt="Gajar ka halwa with almonds and pistachios in a brass bowl"
            />
            <span className="demo-tag micro">
              <Play fill="currentColor" size={12} /> Demo recipe
            </span>
          </span>
          <span className="demo-info">
            <span className="demo-title">Dadi’s Gajar Ka Halwa</span>
            <span className="demo-meta">
              <Clock3 size={14} />
              Ready to explore<span>·</span>
              <Languages size={14} />
              Hindi / Hinglish
            </span>
            <span className="demo-link">
              Try the demo <ArrowRight />
            </span>
          </span>
        </button>
      </div>
      <section className="preview-strip">
        <h2>
          Inside the <em>Andaaz Se</em> Decoder
        </h2>
        <div className="paper preview">
          <span className="example">
            <img src="/ghee.webp" alt="Example of ghee melting in a pan" />
            <span className="stamp">
              <Play size={11} fill="currentColor" />
              01:14
            </span>
          </span>
          <div>
            <div className="micro">What she said</div>
            <q>थोड़ा सा घी डालो</q>
            <p className="quote">thoda sa ghee daalo</p>
          </div>
          <ArrowRight className="flow" size={20} />
          <div>
            <div className="micro">What she did</div>
            <p>
              Added about 2 tbsp of ghee, enough to coat the grated carrots.
            </p>
          </div>
        </div>
      </section>
    </main>
  );
}

function App() {
  const [id, setId] = useState(() => location.hash.slice(1));
  const [record, setRecord] = useState<RecordData>();
  const [error, setError] = useState<unknown>();
  const [started, setStarted] = useState(Date.now);
  const [open, setOpen] = useState(false);
  const [servings, setServings] = useState(0);
  const [revision, refresh] = useState(0);
  function navigate(next: string, copilot = false, status?: string) {
    if (next !== location.hash.slice(1))
      history.pushState(
        null,
        "",
        next ? "#" + next : location.pathname + location.search,
      );
    setRecord(
      status && status !== "READY"
        ? {
            recipe_id: next,
            status,
            video_playback_url: null,
            structured_recipe: null,
            frame_urls_map: {},
          }
        : undefined,
    );
    setError(null);
    setOpen(copilot);
    setServings(0);
    setStarted(Date.now());
    setId(next);
    refresh((r) => r + 1);
    window.scrollTo(0, 0);
  }
  useEffect(() => {
    const pop = () => navigate(location.hash.slice(1));
    window.addEventListener("popstate", pop);
    return () => window.removeEventListener("popstate", pop);
  }, []);
  useEffect(() => {
    if (!id) return;
    const ctrl = new AbortController();
    let timer: number;
    const deadline = window.setTimeout(() => {
      ctrl.abort();
      clearTimeout(timer);
      setError(
        Error(
          "This is taking longer than 10 minutes. You can check again or retry your upload.",
        ),
      );
    }, 600000);
    async function load() {
      try {
        const data = await getRecipe(id, ctrl.signal);
        if (ctrl.signal.aborted) return;
        if (data.status === "FAILED")
          throw Error(data.error_message || "Processing failed. Please retry.");
        if (data.status === "READY") {
          clearTimeout(deadline);
          if (!data.structured_recipe || !data.video_playback_url)
            throw Error("This recipe is missing playback data.");
          setServings(data.structured_recipe.base_servings);
        } else
          timer = window.setTimeout(
            load,
            Date.now() - started >= 60000 ? 6000 : 3000,
          );
        setRecord(data);
      } catch (e) {
        clearTimeout(deadline);
        if (!ctrl.signal.aborted) setError(e);
      }
    }
    void load();
    return () => {
      ctrl.abort();
      clearTimeout(timer);
      clearTimeout(deadline);
    };
  }, [id, revision, started]);
  const ready = record?.status === "READY" ? (record as Ready) : null;
  const recipe = ready?.structured_recipe;
  const demo = () => navigate("demo");
  function upload() {
    if (id) navigate("");
    else document.getElementById("file-picker")?.click();
  }
  return (
    <MotionConfig reducedMotion="user">
      <nav className="nav">
        <div className="nav-inner">
          <button
            className="brand"
            onClick={() => navigate("")}
            aria-label="Andaaz Se home"
          >
            <CookingPot size={23} />
            Andaaz <em>Se</em>
          </button>
          {recipe && (
            <div className="dish-name">
              <strong>{recipe.dish_name}</strong>
              <span className="micro">
                {servings} servings · {recipe.total_estimated_minutes} min ·{" "}
                {recipe.languages_detected.join(" / ")}
              </span>
            </div>
          )}
          <div className="nav-actions">
            <button className="ghost" onClick={upload} aria-label="Upload new">
              <UploadIcon />
              <span>Upload new</span>
            </button>
            <button
              className={"ghost " + (id === "demo" ? "selected" : "")}
              onClick={() =>
                id === "demo" && ready ? window.scrollTo(0, 0) : demo()
              }
            >
              Demo
            </button>
            <button
              className="primary"
              onClick={() => (ready ? setOpen(!open) : navigate("demo", true))}
            >
              <MessageSquare />
              Copilot
            </button>
          </div>
        </div>
      </nav>
      {error && id === "demo" ? (
        <main className="loading paper">
          <h2>Demo unavailable</h2>
          <p role="alert">{describe(error)}</p>
          <button className="primary" onClick={demo}>
            Try again
          </button>
          <button onClick={() => navigate("")}>Upload a video</button>
        </main>
      ) : ready ? (
        <Studio
          key={id}
          data={ready}
          open={open}
          setOpen={setOpen}
          onServings={setServings}
        />
      ) : id === "demo" ? (
        <main className="loading" role="status">
          <ChefHat />
          Opening the demo…
        </main>
      ) : (
        <Landing demo={demo}>
          {error ? (
            <section className="paper progress">
              <Failure error={error} demo={demo} retry={() => navigate("")} />
              <button className="outline" onClick={() => navigate(id)}>
                Check status again
              </button>
            </section>
          ) : id ? (
            <Progress
              status={record?.status || "UPLOADING"}
              started={started}
              detail={record?.status_detail}
            />
          ) : (
            <Upload
              key={revision}
              onStart={(rid, status) => navigate(rid, false, status)}
              demo={demo}
            />
          )}
        </Landing>
      )}
    </MotionConfig>
  );
}
export default App;
