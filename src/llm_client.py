"""Appel au LLM (Ollama en local, ou Groq par API), avec cache sur disque.

Principe du cache : chaque réponse est enregistrée dans
outputs/llm_cache/<tache>/<cle>.json. Si on relance, on relit le fichier
au lieu de rappeler le LLM -> résultats stables et pas de temps perdu
si Colab se déconnecte en plein milieu.

Deux fournisseurs :
- provider="ollama" : modèle qui tourne sur le GPU de Colab (gpt-oss:20b)
- provider="groq"   : modèle hébergé par Groq (openai/gpt-oss-120b),
                      clé dans la variable d'environnement GROQ_API_KEY
"""
import json
import os
import re
import time

from src.config import CFG, CACHE

TEMPERATURE = CFG["llm"]["temperature"]
SEED = CFG["llm"]["seed"]
DEFAULT_MODELS = {"ollama": CFG["llm"]["model"], "groq": "openai/gpt-oss-120b"}

_groq_client = None


def _call_ollama(prompt, model, think, seed=SEED, num_ctx=8192, extra=None):
    import ollama
    options = {"temperature": TEMPERATURE, "seed": seed, "num_ctx": num_ctx}
    options.update(extra or {})
    r = ollama.chat(
        model=model,
        messages=[{"role": "user", "content": prompt}],
        think=think,
        keep_alive="1h",
        options=options,
    )
    return r["message"]["content"], r["message"].get("thinking")


def _call_groq(prompt, model, think, max_retries=8):
    global _groq_client
    import groq
    if _groq_client is None:
        _groq_client = groq.Groq(api_key=os.environ["GROQ_API_KEY"])
    for attempt in range(max_retries):
        try:
            kwargs = dict(model=model,
                          messages=[{"role": "user", "content": prompt}],
                          temperature=TEMPERATURE, seed=SEED)
            if "gpt-oss" in model:          # seul gpt-oss accepte 'low/medium/high'
                kwargs["reasoning_effort"] = think
            r = _groq_client.chat.completions.create(**kwargs)
            msg = r.choices[0].message
            content, reasoning = msg.content or "", getattr(msg, "reasoning", None)
            # certains modèles (Qwen) mettent leur raisonnement dans la réponse
            # entre <think>...</think> : on le sépare de la réponse finale
            m = re.search(r"<think>(.*?)</think>", content, flags=re.S)
            if m:
                reasoning = reasoning or m.group(1).strip()
                content = content.replace(m.group(0), "").strip()
            return content, reasoning
        except groq.RateLimitError:
            # limite gratuite atteinte (tokens/minute) : on attend puis on réessaie
            wait = 20 * (attempt + 1)
            print(f"  limite Groq atteinte, pause {wait} s...")
            time.sleep(wait)
    raise RuntimeError("Groq : trop de tentatives (limite journalière atteinte ?)")


def ask(prompt: str, task: str, key: str, think: str = "low",
        provider: str = "ollama", model: str | None = None, force: bool = False,
        seed: int = SEED, num_ctx: int = 8192, extra_options: dict | None = None) -> str:
    """Envoie `prompt` au LLM et renvoie le texte de la réponse.

    task     : nom du sous-dossier de cache (ex: 'step1_types')
    key      : identifiant unique de l'appel (ex: 'post_12')
    think    : effort de raisonnement de gpt-oss ('low', 'medium', 'high')
    provider : 'ollama' ou 'groq'
    model    : nom du modèle (par défaut celui du provider)
    force    : True pour ignorer le cache et rappeler le LLM
    seed     : graine aléatoire (changer la graine = refaire un tirage)
    num_ctx  : taille max du contexte Ollama (prompt + réponse), en tokens
    extra_options : autres options Ollama (ex: {"num_predict": 4096,
                    "repeat_penalty": 1.15} pour limiter longueur et répétitions)
    """
    model = model or DEFAULT_MODELS[provider]
    path = CACHE / task / f"{key}.json"
    if path.exists() and not force:
        return json.loads(path.read_text(encoding="utf-8"))["response"]

    t0 = time.time()
    if provider == "ollama":
        response, thinking = _call_ollama(prompt, model, think, seed, num_ctx, extra_options)
    elif provider == "groq":
        response, thinking = _call_groq(prompt, model, think)
    else:
        raise ValueError(f"provider inconnu : {provider}")

    record = {
        "provider": provider,
        "model": model,
        "temperature": TEMPERATURE,
        "seed": seed,
        "think": think,
        "extra_options": extra_options,
        "prompt": prompt,
        "response": response or "",
        "thinking": thinking,
        "seconds": round(time.time() - t0, 2),
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(record, ensure_ascii=False, indent=1), encoding="utf-8")
    return record["response"]
