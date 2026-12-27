// v2 local conversations, inference controls and live resource samples.
globalThis.studio = (() => {
  const $ = id => document.getElementById(id);
  const go = name => document.querySelector('[data-tab="' + name + '"]').click();
  let current = null, epoch = 0, searchId = 0, latest = null, active = null;
  const traces = Array.from({length:5}, () => []);
  const call = async (path, body, method = body ? "POST" : "GET") => {
    const r = await fetch("/api/" + path, {method, headers:{"Content-Type":"application/json"},
      body:body ? JSON.stringify(body) : undefined});
    const data = await r.json();
    if (!r.ok || data.ok === false) throw new Error(data.error || "Request failed");
    return data;
  };
  const run = fn => async (...args) => {
    try { await fn(...args); } catch (e) { showToast(e.message); }
  };
  function select(id) {
    current = id;
    $("chatTools").hidden = !id;
    for (const el of $("chatList").children) el.classList.toggle("chosen", el.dataset.id === id);
  }
  const list = run(async () => {
    const version = ++searchId;
    const {chats} = await call("chats?q="+encodeURIComponent($("findChat").value));
    if (version !== searchId) return;
    const items = chats.map(chat => {
      const item = document.createElement("button");
      item.textContent = chat.title;
      item.dataset.id = chat.id;
      item.title = chat.title;
      item.onclick = run(async () => {
        $("chatClearBtn").click();
        const version = epoch;
        const data = await call("chats/"+chat.id);
        if (version !== epoch || chatState.controller || chatState.history.length) return;
        select(chat.id);
        for (const {prompt,answer,model} of data.turns) {
          chatState.history.push({role:"user",content:prompt},{role:"assistant",content:answer});
          appendChatBubble("user",prompt);
          appendChatBubble("assistant",answer).meta.textContent = model;
        }
      });
      return item;
    });
    $("chatList").replaceChildren(...items);
    if (!items.length) $("chatList").textContent = $("findChat").value ? "No matches" : "No saved chats";
    select(current);
  });
  $("newChat").onclick = () => { $("chatClearBtn").click(); $("chatInput").focus(); };
  $("findChat").oninput = list;
  $("remember").checked = localStorage.getItem("saveChats") !== "no";
  $("remember").onchange = () => {
    localStorage.setItem("saveChats",$("remember").checked ? "yes" : "no");
    $("newChat").click();
  };
  $("rename").onclick = run(async () => {
    const title = prompt("New chat name", $("chatList").querySelector(".chosen")?.textContent || "");
    if (title?.trim()) { await call("chats/"+current,{title},"PATCH"); await list(); }
  });
  $("delete").onclick = run(async () => {
    if (current && confirm("Delete this saved chat from this PC?")) {
      const id = current;
      $("newChat").click();
      await call("chats/"+id,{},"DELETE");
      await list();
    }
  });
  $("export").onclick = run(async () => {
    const chat = await call("chats/"+current);
    const text = [chat.title,...chat.turns.map(t=>"You\n"+t.prompt+"\n\n"+t.model+"\n"+t.answer)].join("\n\n");
    const url = URL.createObjectURL(new Blob([text],{type:"text/plain;charset=UTF-8"}));
    const link = document.createElement("a");
    link.download = "HybridTier-"+chat.id+".txt";
    link.href = url;
    link.click();
    setTimeout(()=>URL.revokeObjectURL(url),30000);
  });
  function paint(i, value, unit) {
    const canvas = document.querySelectorAll("#meters canvas")[i], points = traces[i];
    $("stat"+i).textContent = value == null ? "—" : value+unit;
    if (value == null) return;
    points.push(value);
    if (points.length > 32) points.shift();
    const ctx = canvas.getContext("2d");
    ctx.clearRect(0,0,160,38);
    ctx.strokeStyle = ["#47c8ff","#ab9bff","#44dbbc","#efbb69","#77a7ff"][i];
    ctx.lineWidth = 2.5;
    ctx.beginPath();
    const high = i < 3 ? 100 : Math.max(1,...points);
    points.forEach((p,j)=>ctx.lineTo(158-(points.length-1-j)*5,35-p/high*32));
    ctx.stroke();
  }
  async function monitor() {
    try {
      const s = await call("metrics");
      paint(0,s.cpu,"%"); paint(1,s.ram,"%"); paint(2,s.gpu,"%");
      paint(3,s.disk," MiB/s");
      $("ramFree").textContent = s.available;
      $("ramBar").style.width = s.ram+"%";
      $("stat2").title = s.gpu == null ? "No utilization counter. See native GPU calls." : "NVIDIA GPU 0";
    } catch { $("stat0").textContent = "Offline"; }
    setTimeout(monitor,2500);
  }
  let suggested = null, starting = false, download = null;
  const launch = async name => {
    starting = true;
    $("quick").disabled = true;
    $("quickTitle").textContent = "Preparing HybridTier Native…";
    try {
      await call("native/load",{name,automatic:true});
      await sync(true);
      $("chatInput").focus();
    } finally { starting = false; }
  };
  $("quick").onclick = run(async () => {
    if (active) {
      $("chatModelSelect").value = active;
      $("chatInput").focus();
    } else if (suggested) {
      await launch(suggested);
    } else if (confirm("Download Qwen2.5 0.5B (about 400 MB) from Hugging Face and start it on this PC?")) {
      const job = await call("bootstrap/download-model",{model_id:"qwen25-0.5b-q4"});
      download = job.job_id;
      go("hub");
      await fetchBootstrap();
    }
  });
  const sync = run(async (pick=false) => {
    const data = await call("native");
    const models = $("nativeModel"), previous = models.value;
    const sig = JSON.stringify(data.models);
    if (models.dataset.sig !== sig) {
      models.dataset.sig = sig;
      models.replaceChildren(...data.models.map(name => new Option(name,name)));
      if (data.models.includes(previous)) models.value = previous;
      if (!data.models.length) models.add(new Option("No local models",""));
    }
    active = data.active;
    suggested = data.suggested;
    if (!starting || pick) {
      $("quickTitle").textContent = active ? "Local AI ready" : "Start local AI";
      $("quickHint").textContent = active ? active.slice(7) + "  ·  " + data.threads + " CPU threads" +
        (data.stats.gpu ? " + " + data.stats.gpu : "") :
        suggested ? suggested+" found on this PC. Memory and threads are tuned automatically." :
        "Qwen2.5 0.5B · About 400 MB · Runs offline after download.";
      $("quick").textContent = active ? "Use this model" : suggested ? "Start on this PC" : "Download & start";
      $("quick").disabled = data.busy || !!download;
    }
    if (data.stats.gpu_calls && ($("stat2").textContent === "—" || $("stat2").textContent.endsWith("calls"))) {
      $("stat2").textContent = data.stats.gpu_calls+" calls";
    }
    const sel = $("chatModelSelect");
    for (const opt of [...sel.options]) {
      if (opt.value.startsWith("native:") && opt.value !== active) opt.disabled = true;
    }
    if (active) {
      let option = [...sel.options].find(o=>o.value===active);
      if (!option) { option = new Option(active,active); sel.add(option); }
      option.disabled = false;
      option.textContent = active;
      if (pick) sel.value = active;
    }
    const s = data.stats;
    $("nativeState").textContent = data.busy ? "Working" : active || "Unloaded";
    $("nativeLoad").disabled = data.busy || !models.value;
    $("nativeUnload").disabled = data.busy || !active;
    $("nativeInfo").textContent = s.warning || (active ? (s.gpu || "CPU only")+" · "+data.threads+" CPU threads" : "Load local weights to start. Ollama does not need to be running.");
    const scale = 100 / Math.max(1,s.budget_mib || 0);
    $("gpuFill").style.width = ((s.gpu_mib || 0)*scale)+"%";
    $("cpuFill").style.width = (((s.cache_mib || 0)-(s.gpu_mib || 0))*scale)+"%";
    $("nativeStats").replaceChildren(...(active ? [
      ["Total cache",s.cache_mib+" / "+s.budget_mib+" MiB"],["GPU share",s.gpu_mib+" MiB"],
      ["File reads",s.file_read_mib+" MiB"],["CPU calls",s.cpu_calls],["GPU calls",s.gpu_calls],["Packed AVX2",s.accelerated ? s.fast_calls+" calls" : "Off"],
      ["Prompt tokens reused",data.reused],["Cache hits",s.hits],["Evictions",s.evictions],["Prefetched",s.prefetches]
    ]:[]).map(([label,val])=>{
      const item=document.createElement("div"), strong=document.createElement("strong");
      item.textContent=label; strong.textContent=val; item.append(strong); return item;
    }));
  });
  for(let n=1;n<=(navigator.hardwareConcurrency || 8);n++) $("threads").add(new Option(n,n));
  $("nativeLoad").onclick = run(async () => {
    $("nativeLoad").disabled = true;
    try {
      const data=await call("native/load",{name:$("nativeModel").value,threads:+$("threads").value,
        ram:+$("ramCap").value,gpu:+$("gpuCap").value});
      await sync(true);
      go("chat");
      showToast(data.stats.warning || "Native model ready");
    } finally { $("nativeLoad").disabled = false; }
  });
  $("nativeUnload").onclick = run(async () => { await call("native/unload",{}); await sync(); });
  $("update").onclick = run(async () => {
    const data=await call("updates");
    if (data.available) {
      const link = document.createElement("a");
      link.textContent = "Review "+data.latest;
      link.href=data.url;
      link.target="_blank";
      link.className="btn btn-primary";
      $("update").replaceWith(link);
    } else showToast(data.latest ? "No newer release" : "No published releases yet");
  });
  document.addEventListener("click",run(async e=>{
    const btn=e.target.closest("button");
    if (btn?.dataset.go) go(btn.dataset.go);
    if (btn?.dataset.job) {
      await call("downloads/"+btn.dataset.action,{id:btn.dataset.job});
      await fetchBootstrap();
    }
  }));
  list();
  monitor();
  (async function poll(){ await sync(); setTimeout(poll, 2500); })();
  return {
    get active(){ return active; },
    transfer:run(async jobs => {
      const state = jobs[download]?.status;
      if (download && state === "done") {
        const file=download.slice(6);
        download=null;
        await launch(file);
        go("chat");
      } else if (["cancelled","error"].includes(state)) download=null;
    }),
    reset(){epoch++; select(null); $("chatSystemPrompt").value="";},
    stop:run(()=>call("native/stop",{})),
    record(value){ latest = value; paint(4,latest," tok/s"); },
    async save(prompt,answer,model){
      if (!$("remember").checked) return;
      const version=epoch;
      try {
        const data=await call("chats",{id:current,prompt,answer,model});
        if (version===epoch) select(data.id);
        await list();
      } catch { showToast("Could not save this chat on disk"); }
    }
  };
})();
