(ns md-to-html
  "Pure Markdown-to-HTML converter tailored for LaTeX.css and accessible HTML."
  (:require [clojure.string :as str]))

(defn escape-html
  [s]
  (-> (or s "")
      (str/replace "&" "&amp;")
      (str/replace "<" "&lt;")
      (str/replace ">" "&gt;")
      (str/replace "\"" "&quot;")))

(defn slugify
  [text]
  (-> (or text "")
      (str/lower-case)
      (str/replace #"[^a-z0-9\s-]" "")
      (str/trim)
      (str/replace #"\s+" "-")))

(defn- rewrite-md-href
  [href]
  (cond
    (re-matches #"\./[^#]+\.md(#.*)?" href)
    (str/replace href #"\./([^#]+)\.md" "$1.html")
    (re-matches #"[^:/#]+\.md(#.*)?" href)
    (str/replace href #"^([^#]+)\.md" "$1.html")
    :else href))

(defn- protect-tokens
  [text pattern prefix]
  (let [tokens (atom [])
        out    (str/replace
                text
                pattern
                (fn [match]
                  (let [key (str "@@" prefix (count @tokens) "@@")]
                    (swap! tokens conj [key match])
                    key)))]
    [out @tokens]))

(defn- restore-tokens
  [text pairs]
  (reduce (fn [s [k v]] (str/replace s k v)) text pairs))

(defn- apply-inline-tags
  [escaped]
  (-> escaped
      (str/replace #"!\[([^\]]*)\]\(([^)]+)\)"
                   (fn [[_ alt src]]
                     (format (str "<img src=\"%s\" alt=\"%s\" "
                                  "loading=\"lazy\" decoding=\"async\">")
                             src alt)))
      (str/replace #"\[([^\]]+)\]\(([^)]+)\)"
                   (fn [[_ label href]]
                     (format "<a href=\"%s\">%s</a>"
                             (rewrite-md-href href) label)))
      (str/replace #"\*\*([^*]+)\*\*" "<strong>$1</strong>")
      (str/replace #"(?<!\*)\*([^*\n]+)\*(?!\*)" "<em>$1</em>")))

(defn render-inline
  [raw]
  (let [[s1 code-toks] (protect-tokens raw #"`[^`]+`" "CODE")
        [s2 math-toks] (protect-tokens s1 #"\$[^$\n]+\$" "MATH")
        code-html      (map (fn [[k v]]
                              [k (str "<code>"
                                      (escape-html (subs v 1 (dec (count v))))
                                      "</code>")])
                            code-toks)]
    (-> (escape-html s2)
        (apply-inline-tags)
        (restore-tokens math-toks)
        (restore-tokens code-html))))

(defn- split-table-row
  [line]
  (->> (str/split (str/replace (str/trim line) #"^\||\|$" "") #"\|")
       (mapv str/trim)))

(defn- table-sep?
  [line]
  (boolean (re-matches #"\s*\|?\s*:?-{3,}:?(\s*\|\s*:?-{3,}:?)*\s*\|?\s*"
                       (or line ""))))

(defn- render-table-row
  [cells]
  (str "<tr><th scope=\"row\">" (render-inline (first cells)) "</th>"
       (str/join (map #(str "<td>" (render-inline %) "</td>") (rest cells)))
       "</tr>"))

(defn- render-table
  [lines idx]
  (let [headers (split-table-row (first lines))
        rows    (map split-table-row (drop 2 lines))
        cap-id  (str "table-" idx)
        thead   (str "<thead><tr>"
                     (str/join (map #(str "<th scope=\"col\">"
                                          (render-inline %) "</th>") headers))
                     "</tr></thead>")
        tbody   (str "<tbody>" (str/join (map render-table-row rows)) "</tbody>")
        cap     (str "Table " idx ": "
                     (escape-html (str/join ", " (take 3 headers))))]
    (format (str "<div class=\"scroll-wrapper table-wrapper\" role=\"region\" "
                 "tabindex=\"0\" aria-label=\"Data table %d\">"
                 "<table aria-labelledby=\"%s\">"
                 "<caption id=\"%s\" class=\"visually-hidden\">%s</caption>"
                 "%s%s</table></div>")
            idx cap-id cap-id cap thead tbody)))

(defn- take-fenced
  [lines]
  (let [lang   (str/trim (subs (first lines) 3))
        rest-l (rest lines)
        body   (take-while #(not (str/starts-with? (str/trim %) "```")) rest-l)]
    [{:type :code :lang lang :body (str/join "\n" body)}
     (drop (inc (count body)) rest-l)]))

(defn- take-math
  [lines]
  (let [rest-l (rest lines)
        body   (take-while #(not= "$$" (str/trim %)) rest-l)]
    [{:type :math :body (str/join "\n" body)}
     (drop (inc (count body)) rest-l)]))

(defn- take-table
  [lines]
  (let [body (take-while #(and (not (str/blank? %)) (str/includes? % "|"))
                         lines)]
    [{:type :table :lines body} (drop (count body) lines)]))

(defn- take-blockquote
  [lines]
  (let [body  (take-while #(str/starts-with? (str/triml %) ">") lines)
        clean (map #(str/replace-first (str/triml %) #"^>\s?" "") body)]
    [{:type :blockquote :lines clean} (drop (count body) lines)]))

(defn- list-marker
  [line]
  (cond
    (re-matches #"^[-*]\s+.*" line) :ul
    (re-matches #"^\d+\.\s+.*" line) :ol
    :else nil))

(defn- take-list
  [lines]
  (let [kind (list-marker (first lines))
        step (fn [acc rem]
               (if (empty? rem)
                 [acc rem]
                 (let [ln (first rem)]
                   (cond
                     (= kind (list-marker ln))
                     (recur (conj acc (str/replace-first
                                       ln #"^([-*]|\d+\.)\s+" ""))
                            (rest rem))
                     (and (seq acc) (re-matches #"^\s{2,}\S.*" ln))
                     (recur (conj (pop acc)
                                  (str (peek acc) " " (str/trim ln)))
                            (rest rem))
                     :else [acc rem]))))
        [items after] (step [] lines)]
    [{:type kind :items items} after]))

(defn- take-paragraph
  [lines]
  (let [stop? #(or (str/blank? %) (str/starts-with? % "#")
                   (str/starts-with? (str/trim %) "```")
                   (= "$$" (str/trim %)) (str/starts-with? (str/triml %) ">")
                   (list-marker %) (re-matches #"^-{3,}\s*$" (str/trim %)))
        body  (take-while (complement stop?) lines)]
    [{:type :p :text (str/join " " (map str/trim body))}
     (drop (count body) lines)]))

(defn- next-block
  [lines]
  (let [ln (first lines)
        tr (str/trim ln)]
    (cond
      (str/starts-with? tr "```") (take-fenced lines)
      (= "$$" tr) (take-math lines)
      (re-matches #"^-{3,}\s*$" tr) [{:type :hr} (rest lines)]
      (re-matches #"^#{1,6}\s+.*" ln)
      (let [[_ hs txt] (re-matches #"^(#{1,6})\s+(.*)" ln)]
        [{:type :h :level (count hs) :text txt} (rest lines)])
      (and (str/includes? ln "|") (table-sep? (second lines)))
      (take-table lines)
      (str/starts-with? (str/triml ln) ">") (take-blockquote lines)
      (list-marker ln) (take-list lines)
      :else (take-paragraph lines))))

(defn parse-blocks
  [md]
  (loop [lines  (str/split-lines (str/replace (or md "") "\r\n" "\n"))
         blocks []]
    (cond
      (empty? lines) blocks
      (str/blank? (first lines)) (recur (rest lines) blocks)
      :else (let [[b rem] (next-block lines)]
              (recur rem (conj blocks b))))))

(declare render-blocks)

(defn- render-code
  [{:keys [lang body]}]
  (if (= lang "mermaid")
    (format (str "<div class=\"mermaid-wrap\" role=\"region\" "
                 "aria-label=\"Diagram\" tabindex=\"0\">"
                 "<pre class=\"mermaid\">%s</pre></div>")
            (escape-html body))
    (let [lbl (if (= lang "text") "ASCII diagram" (str lang " code"))
          cls (if (str/blank? lang)
                ""
                (format " class=\"language-%s\"" (escape-html lang)))]
      (format (str "<pre role=\"region\" aria-label=\"%s\" "
                   "tabindex=\"0\"><code%s>%s</code></pre>")
              (escape-html lbl) cls (escape-html body)))))

(defn- render-heading
  [{:keys [level text]}]
  (let [tab (if (= level 1) " tabindex=\"-1\"" "")]
    (format "<h%d id=\"%s\"%s>%s</h%d>"
            level (slugify text) tab (render-inline text) level)))

(defn- render-paragraph
  [text]
  (if-let [[_ alt src] (re-matches #"!\[([^\]]*)\]\(([^)]+)\)" text)]
    (format (str "<figure class=\"media-figure\">"
                 "<img src=\"%s\" alt=\"%s\" loading=\"lazy\" "
                 "decoding=\"async\"><figcaption>%s</figcaption></figure>")
            (escape-html src) (escape-html alt) (escape-html alt))
    (str "<p>" (render-inline text) "</p>")))

(defn- render-block
  [block tbl-idx]
  (case (:type block)
    :hr "<hr>"
    :h (render-heading block)
    :p (render-paragraph (:text block))
    :math (str "<div class=\"math-display\">$$\n"
               (escape-html (:body block)) "\n$$</div>")
    :code (render-code block)
    :table (render-table (:lines block) tbl-idx)
    :blockquote (str "<blockquote>"
                     (render-blocks (parse-blocks
                                     (str/join "\n" (:lines block))))
                     "</blockquote>")
    (:ul :ol) (let [tag (name (:type block))]
                (str "<" tag ">"
                     (str/join (map #(str "<li>" (render-inline %) "</li>")
                                    (:items block)))
                     "</" tag ">"))))

(defn render-blocks
  [blocks]
  (let [tbl-n (atom 0)]
    (->> blocks
         (map #(render-block % (when (= :table (:type %)) (swap! tbl-n inc))))
         (str/join "\n"))))

(defn md->html
  [md]
  (-> md parse-blocks render-blocks))

(defn extract-title
  [md fallback]
  (let [h1 (first (filter #(and (= :h (:type %)) (= 1 (:level %)))
                          (parse-blocks md)))]
    (or (:text h1) fallback)))
