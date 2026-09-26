#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
数模论坛 E题讨论区 —— 问题工单整理脚本
================================================
抓取 https://www.shumo.com/forum/forum.php?mod=forumdisplay&fid=147
下的所有主题及回帖，整理成 Markdown 与 HTML 两份文档。

每次运行都会重新联网抓取最新数据，因此新增帖子后重跑一遍即可得到最新结果。

用法（二选一）：
    1) 命令行运行：  python shumo_scraper.py
    2) 双击运行：    运行整理.bat

输出文件：
    问题工单.md
    问题工单.html
"""

import re
import html
import time
import urllib.request

# ================= 可配置项 =================
BASE = "https://www.shumo.com/forum/forum.php"
FID = 147                      # E题讨论区

EXPERT_KEYWORD = "专家"         # 用户名包含此关键字 => 判定为专家
ADMIN_NAMES = {"amao"}          # 管理员/官方账号（既非学生也非专家）
INCLUDE_TIME = True             # 每条发言后是否标注时间
REQUEST_DELAY = 0.4             # 每次请求间隔（秒），降低服务器压力
TIMEOUT = 30                    # 单次请求超时（秒）
RETRY = 3                       # 请求失败重试次数

OUT_MD = "问题工单.md"
OUT_HTML = "问题工单.html"

HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
                  "(KHTML, like Gecko) Chrome/124.0 Safari/537.36",
    "Accept-Language": "zh-CN,zh;q=0.9",
}
# ===========================================


def fetch(url):
    """下载网页并按 GBK 解码（Discuz 论坛为 GBK 编码）。"""
    req = urllib.request.Request(url, headers=HEADERS)
    for i in range(RETRY):
        try:
            with urllib.request.urlopen(req, timeout=TIMEOUT) as r:
                raw = r.read()
            for enc in ("gbk", "utf-8"):
                try:
                    return raw.decode(enc)
                except UnicodeDecodeError:
                    continue
            return raw.decode("gbk", errors="replace")
        except Exception as e:
            if i == RETRY - 1:
                raise
            time.sleep(1.0)
    return ""


def strip_tags(s):
    return html.unescape(re.sub(r"<[^>]+>", "", s))


# ---------------- 主题列表解析 ----------------

def parse_thread_list(text):
    """解析一页主题列表，返回 [(tid, title, starter), ...]（保持页面顺序）。"""
    threads = []
    for m in re.finditer(
        r'<tbody id="(?:stick|normal)thread_(\d+)">(.*?)</tbody>', text, re.S
    ):
        tid, block = m.group(1), m.group(2)
        t = re.search(r'class="s xst">(.*?)</a>', block, re.S)
        title = strip_tags(t.group(1)).strip() if t else ""
        # 第一个 by 单元格是发帖人（cite 与 a 之间可能换行）
        b = re.search(r'<td class="by">.*?<cite>\s*<a[^>]*>([^<]+)</a>', block, re.S)
        starter = html.unescape(b.group(1)).strip() if b else ""
        threads.append((tid, title, starter))
    return threads


def get_total_pages(text):
    m = re.search(r"共\s*(\d+)\s*页", text)
    return int(m.group(1)) if m else 1


def fetch_all_threads():
    """抓取所有页面的主题列表。"""
    threads, page, seen = [], 1, set()
    while True:
        url = f"{BASE}?mod=forumdisplay&fid={FID}&page={page}"
        text = fetch(url)
        page_threads = parse_thread_list(text)
        if not page_threads:
            break
        for item in page_threads:
            if item[0] not in seen:
                seen.add(item[0])
                threads.append(item)
        if page >= get_total_pages(text):
            break
        page += 1
        time.sleep(REQUEST_DELAY)
    return threads


# ---------------- 回帖解析 ----------------

def clean_content(c):
    """把帖子的 HTML 内容清洗成纯文本。"""
    # 去掉“引用”块（保留专家实际回复正文）
    c = re.sub(r'<div class="quote">.*?</div>', "", c, flags=re.S)
    c = re.sub(r"<blockquote>.*?</blockquote>", "", c, flags=re.S)
    # 去掉“本帖最后由 … 编辑”提示
    c = re.sub(r"<i[^>]*class=\"pstatus\"[^>]*>.*?</i>", "", c, flags=re.S)
    # 图片/表情 -> 占位符
    c = re.sub(
        r'<img[^>]*alt="([^"]*)"[^>]*>',
        lambda m: f"[{m.group(1)}]" if m.group(1) else "[图片]",
        c,
    )
    c = re.sub(r"<img[^>]*>", "[图片]", c)
    # 换行
    c = re.sub(r"<br\s*/?>", "\n", c)
    c = re.sub(r"</p>", "\n", c)
    c = re.sub(r"<[^>]+>", "", c)
    c = html.unescape(c)
    # 去掉“本帖最后由 … 编辑”这类残留文本行
    c = re.sub(r"^\s*本帖最后由.*?编辑\s*$", "", c, flags=re.M)
    # 压缩空白
    c = re.sub(r"[ \t]+", " ", c)
    c = re.sub(r"\n\s*\n+", "\n\n", c)
    return c.strip()


def parse_posts(text):
    """解析一个主题页内的所有楼层，返回 [(pid, author, time, content), ...]。"""
    posts = []
    for bm in re.finditer(r'<div id="post_(\d+)"', text):
        pid = bm.group(1)
        nxt = re.search(r'<div id="post_\d+"', text[bm.end():])
        end = (bm.end() + nxt.start()) if nxt else len(text)
        block = text[bm.start():end]

        a = re.search(r'<div class="authi"><a[^>]*class="xw1">([^<]*)</a>', block)
        author = html.unescape(a.group(1)).strip() if a else ""
        ptime = ""
        em = re.search(r'authorposton\d+">(.*?)</em>', block, re.S)
        if em:
            inner = em.group(1)
            t = re.search(r'title="([^"]*)"', inner)          # 新帖：<span title="...">
            if t:
                ptime = t.group(1)
            else:
                t2 = re.search(r'发表于\s*([\d\-: ]+)', inner)  # 老帖：直接文本
                if t2:
                    ptime = t2.group(1).strip()
        c = re.search(r'<td class="t_f" id="postmessage_\d+">(.*?)</td>', block, re.S)
        content = clean_content(c.group(1)) if c else ""
        if author and content:
            posts.append((pid, author, ptime, content))
    return posts


def fetch_all_posts(tid):
    """抓取某个主题的全部楼层（自动翻页）。"""
    posts, page = [], 1
    while True:
        url = f"{BASE}?mod=viewthread&tid={tid}&page={page}"
        text = fetch(url)
        page_posts = parse_posts(text)
        if not page_posts:
            break
        posts.extend(page_posts)
        if page >= get_total_pages(text):
            break
        page += 1
        time.sleep(REQUEST_DELAY)
    return posts


# ---------------- 角色判定 ----------------

def classify(username):
    if EXPERT_KEYWORD and EXPERT_KEYWORD in username:
        return "expert"
    if username in ADMIN_NAMES:
        return "admin"
    return "student"


ROLE_LABEL = {"student": "学生", "expert": "专家", "admin": "官方"}


def fmt_time(t):
    """把 '2026-9-24 19:42:11' / '2013-9-19 01:35:47' 规范成 'YYYY-MM-DD HH:MM'。"""
    m = re.match(r"(\d{4})-(\d{1,2})-(\d{1,2})\s+(\d{1,2}):(\d{1,2})", t or "")
    if m:
        y, mo, d, h, mi = m.groups()
        return f"{y}-{mo:>02}-{d:>02} {h:>02}:{mi:>02}"
    return (t or "")[:16]


# ---------------- Markdown 输出 ----------------

def render_md(threads, posts_map, now):
    lines = [f"# 问题工单（{len(threads)}个）", ""]
    lines.append(f"> 数据来源：数模论坛 E题讨论区（fid={FID}） ｜ 更新时间：{now} ｜ 含置顶帖")
    lines.append("")
    for i, (tid, title, starter) in enumerate(threads, 1):
        srole = ROLE_LABEL[classify(starter)]
        lines.append(f"## {i}. [{title}] {srole}：{starter}")
        lines.append("")
        for pid, author, ptime, content in posts_map.get(tid, []):
            role = classify(author)
            ts = f"（{fmt_time(ptime)}）" if (INCLUDE_TIME and ptime) else ""
            if role == "expert":
                lines.append(f"> **{author} 回复{ts}（⭐E题专家）**：")
                for ln in content.split("\n"):
                    lines.append(f"> {ln}" if ln else ">")
                lines.append("")
            elif role == "admin":
                lines.append(f"**{author}（官方）{ts}**：")
                lines.extend(content.split("\n"))
                lines.append("")
            else:
                lines.append(f"**{author} 问{ts}**：")
                lines.extend(content.split("\n"))
                lines.append("")
    return "\n".join(lines)


# ---------------- HTML 输出 ----------------

CSS = """
:root{
  --bg:#f6f7f9; --card:#ffffff; --ink:#1f2430; --muted:#7a8194;
  --line:#e6e8ee; --brand:#2563eb; --brand-bg:#eef4ff;
  --expert-bg:#eefaf0; --expert-line:#b9e4c0; --expert-ink:#1c7c2f;
  --q-bg:#f4f6fb; --tag:#ffffff;
}
@media (prefers-color-scheme: dark){
  :root{
    --bg:#0f1117; --card:#171a21; --ink:#e6e9f0; --muted:#9aa1b3;
    --line:#262b36; --brand:#6ea8ff; --brand-bg:#15223a;
    --expert-bg:#12251a; --expert-line:#2c5438; --expert-ink:#7fd69a;
    --q-bg:#181c26; --tag:#0f1117;
  }
}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--ink);
  font:15px/1.7 -apple-system,"Segoe UI","Microsoft YaHei",sans-serif;}
.wrap{max-width:920px;margin:0 auto;padding:32px 16px 80px}
h1{font-size:24px;margin:0 0 4px}
.meta{color:var(--muted);font-size:13px;margin:0 0 24px}
.card{background:var(--card);border:1px solid var(--line);border-radius:12px;
  padding:20px 22px;margin:18px 0}
.card h2{font-size:18px;margin:0 0 14px;line-height:1.4}
.thread-no{display:inline-block;min-width:26px;text-align:center;
  background:var(--brand-bg);color:var(--brand);border-radius:6px;
  font-size:13px;padding:1px 7px;margin-right:8px;font-weight:600}
.role-tag{display:inline-block;font-size:11px;font-weight:600;border-radius:6px;
  padding:1px 7px;margin-left:6px;vertical-align:1px}
.role-tag.student{background:var(--brand-bg);color:var(--brand)}
.role-tag.admin{background:#fef3e2;color:#b45309}
.post{padding:10px 0;border-top:1px dashed var(--line)}
.post:first-of-type{border-top:none}
.post-head{font-size:13px;margin-bottom:4px}
.post .who{font-weight:700}
.post .when{color:var(--muted);font-size:12px}
.post .act{color:var(--brand);font-weight:700;margin-right:4px}
.post.expert{background:var(--expert-bg);border:1px solid var(--expert-line);
  border-radius:10px;padding:12px 14px;margin:10px 0}
.post.expert .who{color:var(--expert-ink)}
.post.expert .act{color:var(--expert-ink)}
.star{display:inline-block;background:var(--expert-ink);color:var(--tag);
  font-size:11px;font-weight:700;border-radius:6px;padding:1px 7px;margin-left:6px}
.body{white-space:pre-wrap;word-break:break-word}
"""


def esc(s):
    return html.escape(s, quote=False)


def render_html(threads, posts_map, now):
    parts = [
        "<!DOCTYPE html><html lang='zh-CN'><head><meta charset='utf-8'>",
        "<meta name='viewport' content='width=device-width,initial-scale=1'>",
        f"<title>问题工单（{len(threads)}个）</title>",
        f"<style>{CSS}</style></head><body><div class='wrap'>",
        f"<h1>问题工单（{len(threads)}个）</h1>",
        f"<p class='meta'>数据来源：数模论坛 E题讨论区（fid={FID}） ｜ 更新时间：{esc(now)} ｜ 含置顶帖</p>",
    ]
    for i, (tid, title, starter) in enumerate(threads, 1):
        srole = classify(starter)
        parts.append(
            f"<div class='card'><h2><span class='thread-no'>{i}</span>"
            f"{esc(title)}<span class='role-tag {srole}'>{ROLE_LABEL[srole]} · {esc(starter)}</span></h2>"
        )
        for pid, author, ptime, content in posts_map.get(tid, []):
            role = classify(author)
            ts = f"<span class='when'> · {esc(fmt_time(ptime))}</span>" if (INCLUDE_TIME and ptime) else ""
            if role == "expert":
                act = "回复"
                star = "<span class='star'>⭐ E题专家</span>"
                parts.append(
                    f"<div class='post expert'><div class='post-head'>"
                    f"<span class='act'>{act}</span><span class='who'>{esc(author)}</span>{star}{ts}"
                    f"</div><div class='body'>{esc(content)}</div></div>"
                )
            elif role == "admin":
                parts.append(
                    f"<div class='post'><div class='post-head'>"
                    f"<span class='act'>发布</span><span class='who'>{esc(author)}</span>"
                    f"<span class='role-tag admin'>官方</span>{ts}"
                    f"</div><div class='body'>{esc(content)}</div></div>"
                )
            else:
                parts.append(
                    f"<div class='post'><div class='post-head'>"
                    f"<span class='act'>问</span><span class='who'>{esc(author)}</span>{ts}"
                    f"</div><div class='body'>{esc(content)}</div></div>"
                )
        parts.append("</div>")
    parts.append("</div></body></html>")
    return "\n".join(parts)


# ---------------- 主流程 ----------------

def main():
    now = time.strftime("%Y-%m-%d %H:%M")
    print("正在抓取主题列表 ...")
    threads = fetch_all_threads()
    print(f"  共 {len(threads)} 个主题")

    posts_map = {}
    for i, (tid, title, starter) in enumerate(threads, 1):
        try:
            posts = fetch_all_posts(tid)
            posts_map[tid] = posts
            print(f"  [{i}/{len(threads)}] {title}  · {len(posts)} 楼")
        except Exception as e:
            posts_map[tid] = []
            print(f"  [{i}/{len(threads)}] {title}  · 抓取失败：{e}")
        time.sleep(REQUEST_DELAY)

    total_posts = sum(len(v) for v in posts_map.values())
    md = render_md(threads, posts_map, now)
    html = render_html(threads, posts_map, now)

    with open(OUT_MD, "w", encoding="utf-8") as f:
        f.write(md)
    with open(OUT_HTML, "w", encoding="utf-8") as f:
        f.write(html)

    print(f"\n完成！共 {len(threads)} 个主题、{total_posts} 条发言")
    print(f"已生成：{OUT_MD}  和  {OUT_HTML}")


if __name__ == "__main__":
    main()
