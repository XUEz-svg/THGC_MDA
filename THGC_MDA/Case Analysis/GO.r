install.packages("magrittr")
library(magrittr)
install.packages("readr")
library(readr)
install.packages("dplyr")
library(dplyr)
options(timeout = 600)
options(repos = c(CRAN = "https://mirrors.tuna.tsinghua.edu.cn/CRAN/"))
options(BioC_mirror = "https://mirrors.tuna.tsinghua.edu.cn/bioconductor")

### 1. 环境准备
cat("===== 开始环境准备 =====\n")

if (!require("BiocManager", quietly = TRUE)) {
  install.packages("BiocManager", dependencies = TRUE)
  library(BiocManager)
}

BiocManager::install(version = "3.19", ask = FALSE)

required_packages <- c(
  "clusterProfiler", "org.Hs.eg.db", "enrichplot",
  "ggplot2", "ggrepel", "AnnotationDbi", 
  "tidyverse", "readr", "viridis", "RColorBrewer",
  "circlize", "dplyr", "stringr"
)

installed_packages <- installed.packages()[,"Package"]
missing_packages <- setdiff(required_packages, installed_packages)

if (length(missing_packages) > 0) {
  cat("正在安装缺失的包:", paste(missing_packages, collapse = ", "), "\n")
  BiocManager::install(missing_packages, update = FALSE, ask = FALSE)
} else {
  cat("所有需要的包都已安装\n")
}

cat("加载包...\n")
tryCatch({
  suppressPackageStartupMessages({
    library(clusterProfiler)
    library(org.Hs.eg.db)
    library(enrichplot)
    library(tidyverse)
    library(ggrepel)
    library(viridis)
    library(readr)
    library(RColorBrewer)
    library(circlize)
    library(dplyr)
    library(stringr)
  })
}, error = function(e) {
  cat("包加载错误:", conditionMessage(e), "\n")
  failed_packages <- required_packages[!sapply(required_packages, requireNamespace, quietly = TRUE)]
  cat("请手动安装缺失包: BiocManager::install(c('", paste(failed_packages, collapse = "','"), "')\n")
  stop("关键包加载失败，请检查安装")
})

cat("环境准备完成!\n\n")

### 2. 数据加载与预处理
cat("===== 开始数据加载 =====\n")
tryCatch({
  m1a_disease_df <- read_csv("D:/THGC_MDA/Case Analysis/m1a_disease_predictions_ranked.csv")
  cat("成功读取数据，共", nrow(m1a_disease_df), "行记录\n")
}, error = function(e) {
  stop("数据读取失败: ", conditionMessage(e))
})

threshold <- 0.5
high_prob_genes <- m1a_disease_df %>%
  filter(预测概率 > threshold) %>%
  pull(基因Symbol) %>%
  unique() %>%
  as.character()

cat("预测概率 >", threshold, "的m1A基因数量:", length(high_prob_genes), "\n")

cat("进行基因ID转换...\n")
gene_entrez <- tryCatch({
  cleaned_genes <- high_prob_genes %>%
    gsub("[^[:alnum:]]", "", .) %>%
    gsub("\\s+", "", .)
  
  safe_bitr <- function(symbols) {
    result <- data.frame(SYMBOL = character(), ENTREZID = character())
    for (sym in symbols) {
      converted <- tryCatch({
        bitr(sym, fromType = "SYMBOL", toType = "ENTREZID", OrgDb = org.Hs.eg.db)
      }, error = function(e) {
        cat("跳过无法转换的基因符号:", sym, "\n")
        return(NULL)
      })
      if (!is.null(converted)) {
        result <- rbind(result, converted)
      }
    }
    return(result)
  }
  
  safe_bitr(cleaned_genes)
}, error = function(e) {
  cat("基因ID转换失败: ", conditionMessage(e), "\n")
  cat("尝试备选转换方法...\n")
  
  suppressWarnings({
    mapIds(org.Hs.eg.db,
           keys = high_prob_genes,
           column = "ENTREZID",
           keytype = "SYMBOL",
           multiVals = "first") %>%
      as.data.frame() %>%
      setNames("ENTREZID") %>%
      tibble::rownames_to_column("SYMBOL") %>%
      filter(!is.na(ENTREZID))
  })
})

if (nrow(gene_entrez) == 0) {
  stop("基因ID转换失败：所有基因均无法转换，请检查基因符号")
}

entrez_ids <- gene_entrez$ENTREZID
cat("成功转换", length(entrez_ids), "/", length(high_prob_genes), "个基因ID\n")
cat("无法转换的基因:", setdiff(high_prob_genes, gene_entrez$SYMBOL), "\n\n")

write_csv(gene_entrez, "D:/THGC_MDA/Case Analysis/gene_id_conversion.csv")
cat("基因转换结果已保存\n\n")

### 3. GO富集分析
cat("===== 开始GO富集分析 =====\n")

ego_bp <- tryCatch({
  enrichGO(gene = entrez_ids, OrgDb = org.Hs.eg.db, keyType = "ENTREZID",
           ont = "BP", pAdjustMethod = "BH", pvalueCutoff = 0.05, 
           qvalueCutoff = 0.2, readable = TRUE)
}, error = function(e) {
  cat("GO BP分析错误:", conditionMessage(e), "\n")
  return(NULL)
})

 ego_cc <- tryCatch({
  enrichGO(gene = entrez_ids, OrgDb = org.Hs.eg.db, keyType = "ENTREZID",
           ont = "CC", pAdjustMethod = "BH", pvalueCutoff = 0.05, 
           qvalueCutoff = 0.2, readable = TRUE)
}, error = function(e) {
  cat("GO CC分析错误:", conditionMessage(e), "\n")
  return(NULL)
})

ego_mf <- tryCatch({
  enrichGO(gene = entrez_ids, OrgDb = org.Hs.eg.db, keyType = "ENTREZID",
           ont = "MF", pAdjustMethod = "BH", pvalueCutoff = 0.05, 
           qvalueCutoff = 0.2, readable = TRUE)
}, error = function(e) {
  cat("GO MF分析错误:", conditionMessage(e), "\n")
  return(NULL)
})

cat("GO富集分析完成!\n\n")

### 4. 富集结果可视化
cat("===== 开始结果可视化 =====\n")
dir.create("D:/THGC_MDA/Case Analysis/enrichment_results", showWarnings = FALSE)
create_go_plots <- function(ego_obj, ont_type, top_n = 15) {
  if (is.null(ego_obj) || nrow(ego_obj) == 0) {
    cat("没有", ont_type, "富集结果可可视化\n")
    return(NULL)
  }
  
  # 简化失败就用原始结果
  ego_simplify <- tryCatch(simplify(ego_obj),
                           error = function(e) ego_obj)
  
  ## 1. dotplot
  p1 <- dotplot(ego_simplify, showCategory = top_n,
                title = paste("DOID:4465相关m1A基因的", ont_type, "富集"),
                color = "p.adjust") +
    scale_color_viridis(option = "C", direction = -1) +
    theme_bw(base_size = 12) +                       # ① 白色底板
    theme(plot.background = element_rect(fill = "white", color = NA),  # ② 整张图白
          panel.background = element_rect(fill = "white", color = NA),
          axis.text.y = element_text(size = 10, face = "bold"),
          plot.title = element_text(face = "bold", hjust = 0.5))
  
  ## 2. barplot
  p2 <- barplot(ego_simplify, showCategory = top_n,
                title = paste("DOID:4465相关m1A基因的", ont_type, "富集"),
                color = "p.adjust") +
    scale_fill_viridis(option = "D", direction = -1) +
    theme_bw(base_size = 12) +
    theme(plot.background = element_rect(fill = "white", color = NA),
          panel.background = element_rect(fill = "white", color = NA),
          axis.text.y = element_text(size = 10, face = "bold"),
          plot.title = element_text(face = "bold", hjust = 0.5))
  
  ## 3. 保存带白色背景
  ggsave(paste0("D:/THGC_MDA/Case Analysis/enrichment_results/GO_", ont_type, "_dotplot.png"),
         p1, width = 10, height = 8, dpi = 300, bg = "white")
  ggsave(paste0("D:/THGC_MDA/Case Analysis/enrichment_results/GO_", ont_type, "_barplot.png"),
         p2, width = 10, height = 8, dpi = 300, bg = "white")
  
  cat("保存", ont_type, "完成\n")
  invisible(list(dotplot = p1, barplot = p2))
}

bp_plots <- create_go_plots(ego_bp, "BP")
cc_plots <- create_go_plots(ego_cc, "CC")
mf_plots <- create_go_plots(ego_mf, "MF")

### 5. 绘制弦图 - 每个类别最显著的GO term
cat("===== 开始绘制弦图 =====\n")
create_go_chord_diagram <- function(ego_obj, ont_type, top_terms = 5, max_genes_per_term = 5, filename){
  if (is.null(ego_obj) || nrow(ego_obj) == 0) return(NULL)
  
  ## 1. 最显著 term（提取GO术语并统一定义颜色）
  top_go <- ego_obj@result %>% arrange(p.adjust) %>% head(top_terms)
  go_terms <- top_go$Description  
  n_go <- length(go_terms)  
  go_colors <- colorRampPalette(brewer.pal(8, "Set1"))(n_go)  
  names(go_colors) <- go_terms  
  
  ## 2. 每个 term 只留前 max_genes_per_term 个基因
  gene_term_relations <- map2_df(go_terms, top_go$geneID,  
                                 ~ tibble(Term = .x,
                                          Gene = head(unlist(strsplit(.y, "/")),
                                                      max(5, min(10, round(length(unlist(strsplit(.y, "/"))) * 0.2))))))
  
  ## 3. 关系矩阵
  relation_matrix <- table(gene_term_relations$Gene, gene_term_relations$Term)
  
  ## 4. 颜色（统一GO颜色+基因颜色）
  gene_colors <- colorRampPalette(brewer.pal(9, "RdYlBu"))(nrow(relation_matrix))
  names(gene_colors) <- rownames(relation_matrix)
  
  ## 5. 白色背景 PNG（保持高度，底部留足空间）
  dir.create("D:/THGC_MDA/Case Analysis/enrichment_results", recursive = TRUE, showWarnings = FALSE)
  png(paste0("D:/THGC_MDA/Case Analysis/enrichment_results/GO_", ont_type, "_chord_", filename, ".png"),
      width = 1600, height = 1600, 
      res = 300, bg = "white")
  circos.clear()
  
  # 绘制弦图
  chordDiagram(relation_matrix,
               grid.col = c(go_colors, gene_colors),
               transparency = 0.45,
               annotationTrack = "grid",
               preAllocateTracks = list(track.height = 0.05),
               link.lwd = 1)
  
  # 自定义绘制基因标签
  circos.track(track.index = 1, panel.fun = function(x, y) {
    if (CELL_META$sector.index %in% rownames(relation_matrix)) {
      circos.text(CELL_META$xcenter, CELL_META$ylim[1] - 2, 
                  CELL_META$sector.index, 
                  facing = "clockwise", 
                  niceFacing = TRUE, 
                  cex = 0.6)
    }
  }, bg.border = NA)
  
  # 2. 关键调整：GO标签移到图最下面+解决重叠
  # 1. 拆分：上行 2 个，下行 3 个
  n_up <- 2              # 上行个数
  n_dn <- n_go - n_up    # 下行个数
  
  # 2. 两行 y 坐标
  y_up <- -0.95          # 上行贴近底部
  y_dn <- -1.05          # 下行再往下一点
  y_pos <- c(rep(y_up, n_up), rep(y_dn, n_dn))
  # 3. 两行 x 坐标：上行拉满，下行居中内收
  x_up <- c(-0.95, -0.15)
  x_dn <- c(-0.95, -0.15, 0.5)
  x_pos <- c(x_up, x_dn)
   
  # 4. 缩小字体（从0.7→0.6），若仍重叠可再降为0.5
  text_cex <- 0.6  
  
  # 循环绘制每个GO术语（色块+文字）
  for (i in 1:n_go) {
    current_go <- go_terms[i]
    current_color <- go_colors[current_go]
    
    # 绘制矩形色块（位置随y_pos下移）
    rect(xleft = x_pos[i] - 0.02,  
         ybottom = y_pos[i] - 0.01,  # 色块底部贴近图片底
         xright = x_pos[i] + 0.02,   
         ytop = y_pos[i] + 0.01,     
         col = current_color,        
         border = "white",           
         lwd = 0.5)  
    
    # 绘制GO术语文字（缩小字体+左对齐，避免重叠）
    par(lheight=0.7)
    text(x = x_pos[i] + 0.03,  
         y = y_pos[i], 
         # 可选：长文本换行（用strwrap拆分，超过15字符换行）
         labels = paste(strwrap(current_go, width = 100), collapse = "\n"),  
         cex = text_cex, 
         adj = 0,  # 左对齐
         font = 1)  # 换行后行间距缩小，避免占太多高度
  }
  
  # 标题位置保持上移，避免与弦图重叠
  title(paste("DOID:2526相关m1A基因的", ont_type, "弦图（每条术语≤", max_genes_per_term, "基因）"), 
        cex.main = 1.4, line = 3)
  
  dev.off()
  
  cat("保存", ont_type, "精简弦图完成（基因数≤", max_genes_per_term, "）\n")
  write_csv(gene_term_relations, paste0("D:/THGC_MDA/Case Analysis/enrichment_results", filename, "_top", max_genes_per_term, "_data.csv"))
}

## 使用：每条术语最多 15 个基因
create_go_chord_diagram(ego_bp, "BP", top_terms = 5, filename = "GO_BP_dynamic")
create_go_chord_diagram(ego_cc, "CC", top_terms = 5, filename = "GO_CC_dynamic")
create_go_chord_diagram(ego_mf, "MF", top_terms = 5, filename = "GO_MF_dynamic")
### 6. 结果解读与保存
cat("===== 生成结果报告 =====\n")

extract_results <- function(enrich_obj, type) {
  if (is.null(enrich_obj)) {
    return(data.frame(Note = paste("未执行", type, "分析")))
  }
  if (nrow(enrich_obj@result) == 0) {
    return(data.frame(Note = paste("无显著富集的", type)))
  }
  
  enrich_obj@result %>% 
    dplyr::filter(p.adjust < 0.05) %>%
    dplyr::arrange(p.adjust) %>%
    dplyr::select(Description, GeneRatio, p.adjust, geneID) %>%
    head(5)
}
bp_results <- extract_results(ego_bp, "生物过程")
cc_results <- extract_results(ego_cc, "细胞组分")
mf_results <- extract_results(ego_mf, "分子功能")

report <- paste(
  "\n===== DOID:4465疾病中m1A相关基因GO富集分析报告 =====\n\n",
  "分析基因数量:", length(high_prob_genes), "\n",
  "预测概率阈值:", threshold, "\n\n",
  
  "1. 显著富集的生物过程:\n",
  capture.output(print(bp_results)), "\n\n",
  
  "2. 显著富集的细胞组分:\n",
  capture.output(print(cc_results)), "\n\n",
  
  "3. 显著富集的分子功能:\n",
  capture.output(print(mf_results)), "\n\n",
  
  "===== 生物学意义解读 =====\n\n"
)

if (!is.null(ego_cc) && nrow(ego_cc) > 0) {
  cc_terms <- ego_cc@result$Description[grep("nucleus|cytoplasm|membrane", ego_cc@result$Description, ignore.case = TRUE)]
  if (length(cc_terms) > 0) {
    report <- paste0(report,
      "1. 亚细胞定位分析:\n",
      "   - 显著富集位置:", paste(head(cc_terms, 3), collapse = ", "), "\n",
      "   - 细胞核富集: 表明m1A修饰可能影响转录调控\n",
      "   - 细胞质富集: 提示m1A可能参与mRNA翻译调控\n",
      "   - 膜结构富集: 可能涉及细胞信号转导过程\n\n"
    )
  }
}

if (!is.null(ego_mf) && nrow(ego_mf) > 0) {
  mf_terms <- ego_mf@result$Description[grep("binding|activity|enzyme", ego_mf@result$Description, ignore.case = TRUE)]
  if (length(mf_terms) > 0) {
    report <- paste0(report,
      "2. 分子功能分析:\n",
      "   - 主要功能:", paste(head(mf_terms, 3), collapse = ", "), "\n",
      "   - 结合功能: 表明m1A相关蛋白可能参与蛋白-DNA/RNA相互作用\n",
      "   - 酶活性: 提示可能涉及RNA修饰酶的功能\n\n"
    )
  }
}

if (!is.null(ego_bp) && nrow(ego_bp) > 0) {
  bp_terms <- ego_bp@result$Description[grep("regulation|process|development", ego_bp@result$Description, ignore.case = TRUE)]
  if (length(bp_terms) > 0) {
    report <- paste0(report,
      "3. 生物过程分析:\n",
      "   - 主要过程:", paste(head(bp_terms, 3), collapse = ", "), "\n",
      "   - 调控过程: 表明m1A修饰可能参与基因表达调控\n",
      "   - 发育过程: 提示m1A可能影响细胞分化和发育\n\n"
    )
  }
}

write_lines(report, "D:/THGC_MDA/Case Analysis/enrichment_results/GO_analysis_report.txt")
cat(report)
cat("\n分析结果已保存到 'D:/THGC_MDA/Case Analysis/enrichment_results' 目录\n")

### 7. 结果保存
cat("保存完整结果...\n")

save_results <- function(obj, filename) {
  if (!is.null(obj) && nrow(obj) > 0) {
    write_csv(obj@result, file.path("D:/THGC_MDA/Case Analysis/enrichment_results", filename))
  }
}

save_results(ego_bp, "full_GO_BP_results.csv")
save_results(ego_cc, "full_GO_CC_results.csv")
save_results(ego_mf, "full_GO_MF_results.csv")

high_prob_df <- m1a_disease_df %>%
  filter(预测概率 > threshold) %>%
  arrange(desc(预测概率))

write_csv(high_prob_df, "D:/THGC_MDA/Case Analysis/enrichment_results/high_probability_m1A_genes.csv")

save.image("D:/THGC_MDA/Case Analysis/enrichment_results/GO_analysis_workspace.RData")
cat("GO分析完成! 所有结果已保存。\n")

