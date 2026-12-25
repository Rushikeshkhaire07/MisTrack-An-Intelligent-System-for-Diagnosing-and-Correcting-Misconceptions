"""Curated domain-specific Python library documentation corpus and structure-aware local loader."""

from __future__ import annotations

import ast
import hashlib
import re
from pathlib import Path
from typing import Any

BUILTIN_LIBRARY_DOCS: list[dict[str, Any]] = [
    # --- pandas ---
    {
        "doc_id": "pandas_merge_joins",
        "library": "pandas",
        "version": "2.x",
        "symbol": "pd.merge / DataFrame.merge",
        "section": "Reshaping & Joining",
        "title": "Joining DataFrames with pd.merge()",
        "content": (
            "pd.merge(left, right, how='inner', on=None, left_on=None, right_on=None, suffixes=('_x', '_y'), validate=None) "
            "performs database-style joins on columns or indices. Use how='left', 'right', 'outer', 'inner', or 'cross'. "
            "When key column names differ between frames, specify left_on and right_on. "
            "Pass validate='one_to_one', 'one_to_many', or 'many_to_one' to catch accidental duplicate keys causing row explosions."
        ),
        "code_example": (
            "import pandas as pd\n\n"
            "orders = pd.DataFrame({'order_id': [1, 2], 'cust_id': [10, 20], 'total': [50, 80]})\n"
            "customers = pd.DataFrame({'id': [10, 20], 'name': ['Ada', 'Lin']})\n"
            "merged = pd.merge(\n"
            "    orders, customers,\n"
            "    how='left', left_on='cust_id', right_on='id',\n"
            "    validate='many_to_one',\n"
            ")\n"
        ),
        "source_url": "https://pandas.pydata.org/docs/reference/api/pandas.merge.html",
        "tags": "join sql inner left outer duplicate keys merge validate",
    },
    {
        "doc_id": "pandas_groupby_agg",
        "library": "pandas",
        "version": "2.x",
        "symbol": "DataFrame.groupby / agg",
        "section": "Split-Apply-Combine",
        "title": "Grouped aggregations with named agg()",
        "content": (
            "df.groupby(by, as_index=True, dropna=True) splits rows into groups for aggregation, transformation, or filtering. "
            "Use named aggregation with .agg(new_col=('col', 'func')) to compute multiple metrics cleanly without MultiIndex headers. "
            "Use .transform('mean') when you want the group-level result broadcast back to the original DataFrame row count."
        ),
        "code_example": (
            "summary = df.groupby('department', as_index=False).agg(\n"
            "    headcount=('employee_id', 'count'),\n"
            "    avg_salary=('salary', 'mean'),\n"
            "    max_salary=('salary', 'max'),\n"
            ")\n"
            "df['dept_avg'] = df.groupby('department')['salary'].transform('mean')\n"
        ),
        "source_url": "https://pandas.pydata.org/docs/reference/api/pandas.DataFrame.groupby.html",
        "tags": "groupby aggregate transform count mean sum split apply combine",
    },
    {
        "doc_id": "pandas_loc_iloc_copy",
        "library": "pandas",
        "version": "2.x",
        "symbol": "DataFrame.loc / DataFrame.iloc",
        "section": "Indexing & Selection",
        "title": "Label indexing (.loc), integer indexing (.iloc), and avoiding chained assignment",
        "content": (
            "Use .loc[row_selector, col_selector] for label-based indexing (end label is inclusive in slices) and "
            ".iloc[row_pos, col_pos] for 0-based positional indexing (stop index is exclusive). "
            "Never perform chained assignment such as df[df['a'] > 0]['b'] = 1 because it triggers SettingWithCopyWarning "
            "(or fails under Copy-on-Write in pandas 3.0). Always assign in a single .loc call or make an explicit .copy()."
        ),
        "code_example": (
            "# Safe single-step conditional assignment\n"
            "df.loc[df['score'] >= 90, 'grade'] = 'A'\n\n"
            "# Safe explicit subset copy before mutation\n"
            "high_scores = df.loc[df['score'] >= 90].copy()\n"
            "high_scores['bonus'] = 5\n"
        ),
        "source_url": "https://pandas.pydata.org/docs/user_guide/indexing.html",
        "tags": "loc iloc settingwithcopywarning copy on write chained assignment slice index",
    },
    {
        "doc_id": "pandas_missing_values",
        "library": "pandas",
        "version": "2.x",
        "symbol": "DataFrame.isna / fillna / dropna",
        "section": "Missing Data",
        "title": "Handling NaN and missing values safely",
        "content": (
            "Detect missing values with df.isna() (never compare with == np.nan, because NaN != NaN). "
            "Use df.dropna(subset=['col']) to drop only rows missing critical columns, or "
            "df.fillna({'col': value}) to impute column-specific defaults. Prefer assigning the returned DataFrame "
            "instead of relying on inplace=True, which is discouraged under Copy-on-Write."
        ),
        "code_example": (
            "missing_counts = df.isna().sum()\n"
            "clean = df.dropna(subset=['customer_id']).fillna({'discount': 0.0, 'region': 'unknown'})\n"
        ),
        "source_url": "https://pandas.pydata.org/docs/user_guide/missing_data.html",
        "tags": "nan null missing isna fillna dropna impute inplace",
    },
    {
        "doc_id": "pandas_concat_axis",
        "library": "pandas",
        "version": "2.x",
        "symbol": "pd.concat",
        "section": "Reshaping & Joining",
        "title": "Stacking DataFrames vertically or horizontally with pd.concat()",
        "content": (
            "pd.concat([df1, df2], axis=0, ignore_index=True) stacks DataFrames vertically by aligning column names. "
            "Pass ignore_index=True to reset duplicate row indices into a clean RangeIndex. "
            "Use axis=1 to align side-by-side by row index labels; mismatched indices introduce NaN values."
        ),
        "code_example": (
            "combined = pd.concat([q1_df, q2_df], axis=0, ignore_index=True)\n"
            "wide = pd.concat([features_df, labels_df], axis=1)\n"
        ),
        "source_url": "https://pandas.pydata.org/docs/reference/api/pandas.concat.html",
        "tags": "concat append stack axis ignore_index combine dataframes",
    },
    # --- numpy ---
    {
        "doc_id": "numpy_broadcasting_rules",
        "library": "numpy",
        "version": "2.x",
        "symbol": "numpy.broadcasting",
        "section": "Array Operations",
        "title": "NumPy broadcasting shape compatibility rules",
        "content": (
            "When operating on two arrays, NumPy compares their shapes element-wise starting from the trailing (rightmost) dimension. "
            "Two dimensions are compatible if they are equal, or if one of them is 1. "
            "Missing leading dimensions are treated as 1. Incompatible shapes raise ValueError: operands could not be broadcast together. "
            "Use np.newaxis (or None) or keepdims=True to align dimensions explicitly."
        ),
        "code_example": (
            "import numpy as np\n\n"
            "X = np.ones((4, 3))           # shape (4, 3)\n"
            "row_means = X.mean(axis=1, keepdims=True)  # shape (4, 1)\n"
            "centered = X - row_means      # broadcasts cleanly to (4, 3)\n"
        ),
        "source_url": "https://numpy.org/doc/stable/user/basics.broadcasting.html",
        "tags": "broadcast broadcasting shape dimension keepdims newaxis valueerror",
    },
    {
        "doc_id": "numpy_views_vs_copies",
        "library": "numpy",
        "version": "2.x",
        "symbol": "ndarray slicing / ndarray.copy",
        "section": "Memory Model",
        "title": "Basic slicing returns a view; fancy indexing returns a copy",
        "content": (
            "Basic slices (like a[1:5] or a[:, 0]) share underlying memory with the original ndarray—they are views, "
            "so mutating the slice mutates the parent array. Boolean masks and integer-array fancy indexing (like a[[0, 2]]) "
            "always allocate a new copy. Call .copy() explicitly whenever you need independent storage, and check "
            "np.shares_memory(a, b) when debugging unexpected side effects."
        ),
        "code_example": (
            "a = np.array([10, 20, 30, 40])\n"
            "view = a[1:3]         # shares memory with a\n"
            "safe_copy = a[1:3].copy()\n"
            "print(np.shares_memory(a, view), np.shares_memory(a, safe_copy))  # True False\n"
        ),
        "source_url": "https://numpy.org/doc/stable/user/basics.copies.html",
        "tags": "view copy slice memory aliasing fancy indexing shares_memory",
    },
    {
        "doc_id": "numpy_matmul_vs_elementwise",
        "library": "numpy",
        "version": "2.x",
        "symbol": "np.matmul / @ / np.einsum",
        "section": "Linear Algebra",
        "title": "Matrix multiplication (@ / np.matmul) vs element-wise (*)",
        "content": (
            "The * operator performs element-wise (Hadamard) multiplication, whereas @ (np.matmul) computes matrix multiplication "
            "(inner products along the last axis of the first array and second-to-last axis of the second). "
            "For arbitrary tensor contractions, batch multiplications, or traces, np.einsum('ij,jk->ik', A, B) expresses "
            "index alignment explicitly and avoids reshaping errors."
        ),
        "code_example": (
            "A = np.random.randn(2, 3)\n"
            "B = np.random.randn(3, 4)\n"
            "product = A @ B                           # shape (2, 4)\n"
            "product_ein = np.einsum('ij,jk->ik', A, B) # identical shape (2, 4)\n"
        ),
        "source_url": "https://numpy.org/doc/stable/reference/generated/numpy.einsum.html",
        "tags": "matmul dot einsum multiply matrix linear algebra shape @",
    },
    {
        "doc_id": "numpy_axis_where_masking",
        "library": "numpy",
        "version": "2.x",
        "symbol": "np.where / boolean masking",
        "section": "Array Operations",
        "title": "Vectorized conditionals with np.where() and boolean masks",
        "content": (
            "Replace Python loops over arrays with vectorized boolean masks using & (and), | (or), and ~ (not), "
            "always wrapping each comparison in parentheses due to operator precedence. "
            "np.where(condition, x, y) selects elements from x where condition is True and from y otherwise."
        ),
        "code_example": (
            "vals = np.array([-2, 0, 3, 7])\n"
            "clipped = np.where(vals > 0, vals, 0)\n"
            "mid = vals[(vals >= 0) & (vals <= 5)]\n"
        ),
        "source_url": "https://numpy.org/doc/stable/reference/generated/numpy.where.html",
        "tags": "where mask boolean vectorize condition parentheses precedence",
    },
    # --- scikit-learn ---
    {
        "doc_id": "sklearn_pipeline_leakage",
        "library": "scikit-learn",
        "version": "1.x",
        "symbol": "sklearn.pipeline.Pipeline",
        "section": "Model Validation",
        "title": "Preventing data leakage with Pipeline and ColumnTransformer",
        "content": (
            "Calling StandardScaler().fit_transform(X) before train_test_split or cross-validation leaks test-set mean and variance "
            "into training. Wrap preprocessing and estimators inside sklearn.pipeline.Pipeline so every fold fits transformers "
            "strictly on training indices and calls only .transform() on validation/test data."
        ),
        "code_example": (
            "from sklearn.pipeline import Pipeline\n"
            "from sklearn.preprocessing import StandardScaler\n"
            "from sklearn.linear_model import LogisticRegression\n"
            "from sklearn.model_selection import cross_val_score\n\n"
            "pipe = Pipeline([\n"
            "    ('scaler', StandardScaler()),\n"
            "    ('clf', LogisticRegression()),\n"
            "])\n"
            "scores = cross_val_score(pipe, X, y, cv=5, scoring='f1')\n"
        ),
        "source_url": "https://scikit-learn.org/stable/modules/compose.html",
        "tags": "pipeline data leakage scaler fit_transform cross validation cv columntransformer",
    },
    {
        "doc_id": "sklearn_train_test_split",
        "library": "scikit-learn",
        "version": "1.x",
        "symbol": "sklearn.model_selection.train_test_split",
        "section": "Model Validation",
        "title": "Reproducible stratified splitting with train_test_split()",
        "content": (
            "Pass random_state for reproducible splits and stratify=y for imbalanced classification datasets so class proportions "
            "stay consistent between training and test partitions. For time-series data, do not shuffle—use TimeSeriesSplit instead "
            "to prevent future information from leaking into past predictions."
        ),
        "code_example": (
            "from sklearn.model_selection import train_test_split\n\n"
            "X_train, X_test, y_train, y_test = train_test_split(\n"
            "    X, y, test_size=0.2, random_state=42, stratify=y\n"
            ")\n"
        ),
        "source_url": "https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.train_test_split.html",
        "tags": "split stratify random_state imbalanced classification train test",
    },
    {
        "doc_id": "sklearn_gridsearchcv",
        "library": "scikit-learn",
        "version": "1.x",
        "symbol": "sklearn.model_selection.GridSearchCV",
        "section": "Hyperparameter Tuning",
        "title": "Tuning Pipeline hyperparameters with GridSearchCV",
        "content": (
            "Use double-underscore notation ('step_name__param_name') to tune parameters inside a Pipeline with GridSearchCV "
            "or RandomizedSearchCV. Set refit=True (default) to automatically retrain best_estimator_ on the full training set, "
            "and always evaluate final generalization on a held-out test set untouched during search."
        ),
        "code_example": (
            "from sklearn.model_selection import GridSearchCV\n\n"
            "param_grid = {'clf__C': [0.1, 1.0, 10.0]}\n"
            "search = GridSearchCV(pipe, param_grid, cv=5, scoring='roc_auc', n_jobs=-1)\n"
            "search.fit(X_train, y_train)\n"
            "best_model = search.best_estimator_\n"
        ),
        "source_url": "https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.GridSearchCV.html",
        "tags": "gridsearchcv hyperparameter tuning pipeline double underscore cv refit",
    },
    # --- fastapi ---
    {
        "doc_id": "fastapi_depends_di",
        "library": "fastapi",
        "version": "0.11x+",
        "symbol": "fastapi.Depends",
        "section": "Dependencies",
        "title": "Dependency injection and resource cleanup with Depends()",
        "content": (
            "FastAPI's Depends() injects shared services, auth checks, or database sessions into path operations. "
            "Using yield inside a dependency function guarantees teardown logic (such as closing a DB connection) runs "
            "in a finally block after the HTTP response is sent."
        ),
        "code_example": (
            "from fastapi import Depends, FastAPI\n\n"
            "def get_db():\n"
            "    db = open_session()\n"
            "    try:\n"
            "        yield db\n"
            "    finally:\n"
            "        db.close()\n\n"
            "@app.get('/items')\n"
            "def list_items(db=Depends(get_db)):\n"
            "    return db.fetch_all()\n"
        ),
        "source_url": "https://fastapi.tiangolo.com/tutorial/dependencies/",
        "tags": "fastapi depends dependency injection yield cleanup database session",
    },
    {
        "doc_id": "fastapi_sync_vs_async",
        "library": "fastapi",
        "version": "0.11x+",
        "symbol": "async def vs def endpoints",
        "section": "Concurrency",
        "title": "Choosing between async def and plain def path operations",
        "content": (
            "Declare an endpoint with plain def when it calls blocking I/O (like sqlite3, requests, or CPU-heavy work); "
            "FastAPI automatically executes plain def handlers in an external threadpool so the event loop stays responsive. "
            "Use async def only when awaiting non-blocking async libraries (like httpx.AsyncClient or asyncpg)."
        ),
        "code_example": (
            "@app.get('/blocking')\n"
            "def blocking_route():\n"
            "    # Runs safely in FastAPI's worker threadpool\n"
            "    return query_sqlite()\n\n"
            "@app.get('/nonblocking')\n"
            "async def async_route():\n"
            "    return await async_fetch()\n"
        ),
        "source_url": "https://fastapi.tiangolo.com/async/",
        "tags": "async def threadpool event loop blocking io sqlite requests concurrency",
    },
    # --- pytorch ---
    {
        "doc_id": "pytorch_eval_no_grad",
        "library": "pytorch",
        "version": "2.x",
        "symbol": "model.eval() / torch.no_grad()",
        "section": "Evaluation & Inference",
        "title": "Always pair model.eval() with torch.no_grad() during evaluation",
        "content": (
            "model.eval() and torch.no_grad() serve distinct purposes: model.eval() switches layers like Dropout and BatchNorm "
            "to inference behavior, while torch.no_grad() (or torch.inference_mode()) disables autograd graph construction "
            "to cut memory use and speed up forward passes. Remember to switch back with model.train() before resuming training."
        ),
        "code_example": (
            "model.eval()\n"
            "with torch.inference_mode():\n"
            "    preds = model(x_val)\n"
            "    val_loss = loss_fn(preds, y_val)\n"
            "model.train()\n"
        ),
        "source_url": "https://pytorch.org/docs/stable/generated/torch.no_grad.html",
        "tags": "pytorch eval no_grad inference_mode dropout batchnorm autograd memory",
    },
    {
        "doc_id": "pytorch_zero_grad_detach",
        "library": "pytorch",
        "version": "2.x",
        "symbol": "optimizer.zero_grad() / Tensor.detach()",
        "section": "Autograd & Training Loop",
        "title": "Clearing accumulated gradients and detaching logged losses",
        "content": (
            "PyTorch accumulates gradients into .grad on every .backward() call, so call optimizer.zero_grad(set_to_none=True) "
            "before each optimization step (unless intentionally doing gradient accumulation). "
            "When tracking metrics across batches, append loss.item() or tensor.detach() instead of the live tensor—holding "
            "a graph-attached tensor keeps the entire computation graph in GPU memory and leaks VRAM."
        ),
        "code_example": (
            "optimizer.zero_grad(set_to_none=True)\n"
            "loss = loss_fn(model(x), y)\n"
            "loss.backward()\n"
            "optimizer.step()\n"
            "running_loss += loss.item()  # Python float, no graph retention\n"
        ),
        "source_url": "https://pytorch.org/docs/stable/optim.html",
        "tags": "pytorch zero_grad backward detach item vram memory leak training loop",
    },
    {
        "doc_id": "pytorch_device_mismatch",
        "library": "pytorch",
        "version": "2.x",
        "symbol": "Tensor.to(device) / Module.to(device)",
        "section": "Devices & CUDA",
        "title": "Resolving CPU vs CUDA tensor device mismatch errors",
        "content": (
            "RuntimeError: Expected all tensors to be on the same device occurs when a model lives on CUDA/MPS while input "
            "batches remain on CPU (or vice versa). Define a single device variable and call .to(device) on both the model "
            "and every batch tensor, remembering that tensor.to() is out-of-place and must be reassigned."
        ),
        "code_example": (
            "device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')\n"
            "model = model.to(device)\n"
            "x_batch = x_batch.to(device, non_blocking=True)\n"
            "y_batch = y_batch.to(device, non_blocking=True)\n"
        ),
        "source_url": "https://pytorch.org/docs/stable/notes/cuda.html",
        "tags": "pytorch cuda cpu device mismatch runtimeerror to device mps",
    },
    # --- python_stdlib ---
    {
        "doc_id": "stdlib_collections_counter",
        "library": "python_stdlib",
        "version": "3.11+",
        "symbol": "collections.Counter / defaultdict",
        "section": "Standard Library Containers",
        "title": "Fast frequency counting and grouping with Counter and defaultdict",
        "content": (
            "collections.Counter counts hashable items cleanly and exposes .most_common(n), arithmetic updates, and 0 defaults "
            "for missing keys. collections.defaultdict(list) eliminates boilerplate if-key-not-in-dict checks when grouping records."
        ),
        "code_example": (
            "from collections import Counter, defaultdict\n\n"
            "counts = Counter(['a', 'b', 'a', 'c', 'a'])\n"
            "top = counts.most_common(2)  # [('a', 3), ('b', 1)]\n\n"
            "groups = defaultdict(list)\n"
            "for key, val in [('x', 1), ('x', 2), ('y', 3)]:\n"
            "    groups[key].append(val)\n"
        ),
        "source_url": "https://docs.python.org/3/library/collections.html",
        "tags": "collections counter defaultdict most_common grouping frequency dict",
    },
    {
        "doc_id": "stdlib_pathlib",
        "library": "python_stdlib",
        "version": "3.11+",
        "symbol": "pathlib.Path",
        "section": "Filesystem",
        "title": "Cross-platform file paths with pathlib.Path",
        "content": (
            "Prefer pathlib.Path over os.path string concatenation for Windows/POSIX portability. "
            "Join segments with /, resolve relative paths via Path(__file__).resolve().parent, create nested folders "
            "with mkdir(parents=True, exist_ok=True), and read/write UTF-8 text explicitly with encoding='utf-8'."
        ),
        "code_example": (
            "from pathlib import Path\n\n"
            "out = Path(__file__).resolve().parent / 'data' / 'report.json'\n"
            "out.parent.mkdir(parents=True, exist_ok=True)\n"
            "out.write_text('{\"ok\": true}', encoding='utf-8')\n"
        ),
        "source_url": "https://docs.python.org/3/library/pathlib.html",
        "tags": "pathlib path windows os.path mkdir utf-8 read_text write_text",
    },
    {
        "doc_id": "stdlib_asyncio_gather",
        "library": "python_stdlib",
        "version": "3.11+",
        "symbol": "asyncio.gather / TaskGroup",
        "section": "Concurrency",
        "title": "Running concurrent coroutines with asyncio.gather() and TaskGroup",
        "content": (
            "asyncio.gather(*coros, return_exceptions=False) schedules multiple coroutines concurrently on one event loop "
            "and returns results in input order. In Python 3.11+, asyncio.TaskGroup offers structured concurrency that cancels "
            "sibling tasks cleanly if one fails. Avoid calling blocking time.sleep() inside async functions—use await asyncio.sleep()."
        ),
        "code_example": (
            "import asyncio\n\n"
            "async def fetch_all(urls):\n"
            "    async with asyncio.TaskGroup() as tg:\n"
            "        tasks = [tg.create_task(fetch_one(u)) for u in urls]\n"
            "    return [t.result() for t in tasks]\n"
        ),
        "source_url": "https://docs.python.org/3/library/asyncio-task.html",
        "tags": "asyncio gather taskgroup coroutine concurrency await event loop",
    },
]


def _make_doc_id(prefix: str, path: Path, section: str, idx: int) -> str:
    raw = f"{prefix}:{path.as_posix()}:{section}:{idx}"
    digest = hashlib.sha1(raw.encode("utf-8")).hexdigest()[:12]
    safe_prefix = re.sub(r"[^a-zA-Z0-9_]+", "_", prefix.lower()).strip("_") or "doc"
    return f"{safe_prefix}_{digest}"


def _split_markdown_sections(text: str, max_chars: int = 1200) -> list[tuple[str, str, str]]:
    """Split Markdown/plain text by headings while preserving fenced code blocks."""
    heading_re = re.compile(r"^(#{1,3})\s+(.+)$")
    fence_re = re.compile(r"```(?:python|py)?\s*(.*?)```", re.DOTALL | re.IGNORECASE)

    sections: list[tuple[str, str]] = []
    current_title = "Overview"
    buf: list[str] = []
    in_fence = False

    for line in text.splitlines():
        if line.strip().startswith("```"):
            in_fence = not in_fence
            buf.append(line)
            continue
        if not in_fence:
            m = heading_re.match(line.strip())
            if m:
                if buf:
                    body = "\n".join(buf).strip()
                    if body:
                        sections.append((current_title, body))
                current_title = m.group(2).strip()
                buf = []
                continue
        buf.append(line)

    if buf:
        body = "\n".join(buf).strip()
        if body:
            sections.append((current_title, body))

    results: list[tuple[str, str, str]] = []
    for title, body in sections:
        code_blocks = [cb.strip() for cb in fence_re.findall(body) if cb.strip()]
        prose = fence_re.sub("", body).strip()
        code_example = "\n\n".join(code_blocks[:2])
        if len(prose) <= max_chars:
            results.append((title, prose or body, code_example))
        else:
            # Chunk long prose along paragraph boundaries
            paragraphs = [p.strip() for p in re.split(r"\n\s*\n", prose) if p.strip()]
            chunk_parts: list[str] = []
            chunk_len = 0
            part_idx = 1
            for para in paragraphs:
                if chunk_parts and chunk_len + len(para) > max_chars:
                    results.append((f"{title} (part {part_idx})", "\n\n".join(chunk_parts), code_example if part_idx == 1 else ""))
                    chunk_parts = []
                    chunk_len = 0
                    part_idx += 1
                chunk_parts.append(para)
                chunk_len += len(para) + 2
            if chunk_parts:
                results.append((f"{title} (part {part_idx})" if part_idx > 1 else title, "\n\n".join(chunk_parts), code_example if part_idx == 1 else ""))
    return results


def _split_python_file(source: str, file_path: Path) -> list[tuple[str, str, str, str]]:
    """Extract module/function/class docstrings and signatures via AST without executing code."""
    chunks: list[tuple[str, str, str, str]] = []
    lines = source.splitlines()
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return [("Module", file_path.stem, source[:1200], "")]

    mod_doc = ast.get_docstring(tree)
    if mod_doc:
        chunks.append((f"{file_path.stem} module", file_path.stem, mod_doc, ""))

    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            doc = ast.get_docstring(node) or ""
            start = max(node.lineno - 1, 0)
            end = min(getattr(node, "end_lineno", start + 12), start + 24)
            snippet = "\n".join(lines[start:end])
            symbol = f"{file_path.stem}.{node.name}"
            prose = doc or f"Definition of {type(node).__name__} `{symbol}` in {file_path.name}."
            chunks.append((node.name, symbol, prose, snippet))
    return chunks


def load_local_docs(docs_dir: Path | str, library: str = "custom", version: str = "local") -> list[dict[str, Any]]:
    """Load and structure-aware chunk local .md, .txt, and .py files into RAG document records."""
    root = Path(docs_dir)
    if not root.exists() or not root.is_dir():
        raise FileNotFoundError(f"Docs directory not found: {root}")

    records: list[dict[str, Any]] = []
    for path in sorted(root.rglob("*")):
        if not path.is_file() or path.suffix.lower() not in {".md", ".txt", ".py"}:
            continue
        text = path.read_text(encoding="utf-8", errors="replace")
        if not text.strip():
            continue

        if path.suffix.lower() == ".py":
            for idx, (title, symbol, prose, code) in enumerate(_split_python_file(text, path)):
                records.append(
                    {
                        "doc_id": _make_doc_id(library, path, symbol, idx),
                        "library": library,
                        "version": version,
                        "symbol": symbol,
                        "section": path.name,
                        "title": title,
                        "content": prose,
                        "code_example": code,
                        "source_url": path.as_posix(),
                        "tags": f"{library} {path.stem} {symbol}".lower(),
                    }
                )
        else:
            for idx, (title, prose, code) in enumerate(_split_markdown_sections(text)):
                records.append(
                    {
                        "doc_id": _make_doc_id(library, path, title, idx),
                        "library": library,
                        "version": version,
                        "symbol": path.stem,
                        "section": title,
                        "title": title,
                        "content": prose,
                        "code_example": code,
                        "source_url": path.as_posix(),
                        "tags": f"{library} {path.stem} {title}".lower(),
                    }
                )
    return records
