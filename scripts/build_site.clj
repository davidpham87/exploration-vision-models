(ns build-site
  "Builds the LaTeX.css static GitHub Pages site from docs/*.md into _site/."
  (:require [babashka.fs :as fs]
            [clojure.string :as str]
            [md-to-html :as md]))

(def ^:private drive-url
  "https://drive.google.com/drive/folders/1_3m6ediYsd-gqXOBn5Hh1ZlQHZoutljJ")

(def ^:private repo-url
  "https://github.com/davidpham87/exploration-vision-models")

(def ^:private pages
  [{:slug "index" :nav "Home" :title "Exploration of Vision Models"}
   {:slug "litert-gan-style-transfer-guide"
    :nav  "LiteRT Guide"
    :src  "docs/litert-gan-style-transfer-guide.md"
    :desc "Tiny GANs, LoRA merging, quantization, on-device LiteRT, and masks."}
   {:slug "datasets"
    :nav  "Datasets"
    :src  "docs/datasets.md"
    :desc "Open-source style transfer datasets, sizes, licenses, and T4 combos."}
   {:slug "storage-sr-deblur-strategy"
    :nav  "Storage & SR"
    :src  "docs/storage-sr-deblur-strategy.md"
    :desc "AVIF/JXL/WebP formats, super-resolution upscaling, and deblurring."}
   {:slug "comicspap-litert-gan-plan"
    :nav  "ComicsPAP Plan"
    :src  "docs/comicspap-litert-gan-plan.md"
    :desc "Bubble-free comic panel cropping and LiteRT GAN training plan."}])

(def ^:private katex-tags
  (str "<link rel=\"stylesheet\" href=\"https://cdn.jsdelivr.net/"
       "npm/katex@0.16.21/dist/katex.min.css\">"
       "<script defer src=\"https://cdn.jsdelivr.net/"
       "npm/katex@0.16.21/dist/katex.min.js\"></script>"
       "<script defer src=\"https://cdn.jsdelivr.net/"
       "npm/katex@0.16.21/dist/contrib/auto-render.min.js\""
       " onload=\"renderMathInElement(document.body,{delimiters:"
       "[{left:'$$',right:'$$',display:true},"
       "{left:'$',right:'$',display:false}]});\"></script>"))

(def ^:private mermaid-tags
  (str "<script type=\"module\">"
       "import mermaid from 'https://cdn.jsdelivr.net/npm/mermaid@11/dist/mermaid.esm.min.mjs';"
       "const dark = window.matchMedia('(prefers-color-scheme: dark)').matches;"
       "mermaid.initialize({startOnLoad:true, theme: dark ? 'dark' : 'neutral',"
       " fontFamily:'Latin Modern, Georgia, serif'});"
       "</script>"))

(defn- render-nav
  [active-slug]
  (let [link  (fn [{:keys [slug nav]}]
                (let [cur (when (= slug active-slug) " aria-current=\"page\"")]
                  (format "<li><a href=\"%s.html\"%s>%s</a></li>"
                          slug (or cur "") (md/escape-html nav))))
        items (str/join (map link pages))]
    (str "<nav class=\"site-nav\" aria-label=\"Primary\">"
         "<ul class=\"site-nav-list\" role=\"list\">" items
         "<li><a href=\"" drive-url "\" rel=\"noopener\">Drive ↗</a></li>"
         "<li><a href=\"" repo-url "\" rel=\"noopener\">GitHub ↗</a></li>"
         "</ul></nav>")))

(defn- head-html
  [title math? mermaid?]
  (str "<head><meta charset=\"utf-8\">"
       "<meta name=\"viewport\" content=\"width=device-width, initial-scale=1.0\">"
       "<title>" (md/escape-html title) " | exploration-vision-models</title>"
       "<link rel=\"stylesheet\" href=\"https://unpkg.com/latex.css@1.14.0/style.css\">"
       "<link rel=\"stylesheet\" href=\"assets/site.css\">"
       (when math? katex-tags)
       (when mermaid? mermaid-tags) "</head>"))

(defn- layout
  [{:keys [slug title body math? mermaid?]}]
  (str "<!DOCTYPE html>\n<html lang=\"en\" class=\"latex-dark-auto\">\n"
       (head-html title math? mermaid?) "\n<body>\n"
       "  <a class=\"skip-link\" href=\"#main-content\">Skip to main content</a>\n"
       "  <header class=\"site-header\">" (render-nav slug) "</header>\n"
       "  <main id=\"main-content\" tabindex=\"-1\"><article>\n"
       body "\n</article></main>\n"
       "  <footer class=\"site-footer\"><hr>"
       "<p>Styled with <a href=\"https://latex.vercel.app/\">LaTeX.css</a> · "
       "Built with <a href=\"https://babashka.org/\">Babashka</a> · "
       "<a href=\"" repo-url "\">Source on GitHub</a></p></footer>\n"
       "</body>\n</html>\n"))

(defn- guide-list-html
  []
  (->> (rest pages)
       (map (fn [{:keys [slug nav desc]}]
              (format "<li><a href=\"%s.html\"><strong>%s</strong></a> — %s</li>"
                      slug (md/escape-html nav) (md/escape-html desc))))
       (str/join "\n")))

(defn- index-body
  []
  (str "<h1 class=\"site-title\">Exploration of Vision Models</h1>\n"
       "<p class=\"author\">David Pham<br>December 2026</p>\n"
       "<div class=\"abstract\"><h2>Abstract</h2>"
       "<p>Practical notes for building small LiteRT GANs for on-device image "
       "style transfer. Covers LoRA merging, quantization with "
       "<code>litert-torch</code> and <code>litert-quantizer</code>, "
       "open-source datasets, object masking, and storage-efficient "
       "super-resolution and deblurring workflows.</p></div>\n"
       "<h2>Guides</h2>\n<ol>\n" (guide-list-html) "\n</ol>\n"
       "<h2>Workspace Resources</h2>\n<ul>"
       "<li><a href=\"" drive-url "\" rel=\"noopener\">"
       "<strong>Shared Google Drive Repository</strong></a> — "
       "<code>pictures/</code>, <code>weights/</code>, and <code>docs/</code> "
       "(anyone with the link, reader).</li>"
       "<li><a href=\"" repo-url "\" rel=\"noopener\">"
       "<strong>GitHub Repository</strong></a> — Clojure/ClojureScript "
       "template, Babashka site builder, and guides.</li></ul>\n"))

(defn- build-doc!
  [out-dir {:keys [slug src]}]
  (let [raw  (slurp src)
        html (layout {:slug     slug
                      :title    (md/extract-title raw slug)
                      :body     (md/md->html raw)
                      :math?    (str/includes? raw "$")
                      :mermaid? (str/includes? raw "```mermaid")})]
    (spit (str (fs/path out-dir (str slug ".html"))) html)
    (str slug ".html")))

(defn -main
  [& [out-arg]]
  (let [out-dir (or out-arg "_site")]
    (fs/delete-tree out-dir)
    (fs/create-dirs out-dir)
    (fs/copy-tree "site/assets" (fs/path out-dir "assets")
                  {:replace-existing true})
    (spit (str (fs/path out-dir ".nojekyll")) "")
    (spit (str (fs/path out-dir "index.html"))
          (layout {:slug "index" :title "Home"
                   :body (index-body) :math? false :mermaid? false}))
    (let [built (mapv #(build-doc! out-dir %) (rest pages))]
      (println "Built" (inc (count built)) "pages into" (str out-dir "/"))
      (doseq [p (cons "index.html" built)] (println " -" p)))))

(apply -main *command-line-args*)
