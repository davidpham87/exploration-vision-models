(ns md-to-html-test
  (:require [clojure.string :as str]
            [clojure.test :refer [deftest is testing]]
            [md-to-html :as md]))

(deftest inline-and-math-preservation-test
  (testing "Escapes HTML, rewrites .md links, preserves KaTeX math and code"
    (let [out (md/render-inline
               "Use **bold**, `a < b`, $W' = W + BA$, and [x](./datasets.md).")]
      (is (str/includes? out "<strong>bold</strong>"))
      (is (str/includes? out "<code>a &lt; b</code>"))
      (is (str/includes? out "$W' = W + BA$"))
      (is (str/includes? out "<a href=\"datasets.html\">x</a>")))))

(deftest table-accessibility-test
  (testing "Tables emit region wrapper, caption, and scoped headers"
    (let [src "| Name | Size |\n| :--- | :--- |\n| **MetFaces** | 1.6 GB |"
          out (md/md->html src)]
      (is (str/includes? out "role=\"region\""))
      (is (str/includes? out "tabindex=\"0\""))
      (is (str/includes? out "<th scope=\"col\">Name</th>"))
      (is (str/includes? out "<th scope=\"row\"><strong>MetFaces</strong></th>")))))

(deftest code-fence-and-math-block-test
  (testing "Fenced code blocks are keyboard-scrollable and math stays intact"
    (let [src "```text\nA --> B\n```\n\n$$\nx = 1\n$$"
          out (md/md->html src)]
      (is (str/includes? out "<pre role=\"region\" aria-label=\"ASCII diagram\" tabindex=\"0\">"))
      (is (str/includes? out "$$\nx = 1\n$$")))))

(deftest heading-slug-and-title-test
  (testing "Extracts H1 title and produces stable heading IDs"
    (let [src "# Tiny LiteRT GANs\n\n## Step 1: Start"
          out (md/md->html src)]
      (is (= "Tiny LiteRT GANs" (md/extract-title src "Fallback")))
      (is (str/includes? out "<h1 id=\"tiny-litert-gans\" tabindex=\"-1\">"))
      (is (str/includes? out "<h2 id=\"step-1-start\">")))))

(deftest list-continuation-test
  (testing "Indented continuation lines merge into the previous list item"
    (let [src "1. First line\n   second line.\n2. Next item."
          out (md/md->html src)]
      (is (str/includes? out "<li>First line second line.</li>"))
      (is (str/includes? out "<li>Next item.</li>")))))

(deftest mermaid-and-figure-test
  (testing "Renders mermaid fences and standalone images as figures"
    (let [src "```mermaid\nflowchart LR\n  A[\"In\"] --> B[\"Out\"]\n```\n\n![3D demo](assets/gifs/demo.gif)"
          out (md/md->html src)]
      (is (str/includes? out "<pre class=\"mermaid\">"))
      (is (str/includes? out "A[&quot;In&quot;] --&gt; B[&quot;Out&quot;]"))
      (is (str/includes? out "<figure class=\"media-figure\">"))
      (is (str/includes? out "<img src=\"assets/gifs/demo.gif\" alt=\"3D demo\"")))))
