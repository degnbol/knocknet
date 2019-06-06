
setwd("/Users/christian/Google Drev/PK_TF_X/knocknet/data/yeast")

tf_ko_table = read.csv("TF_knockouts.csv", header=T, row.names=1)
pk_ko_table = read.csv("PK_knockouts.csv", header=T, row.names=1)
length(rownames(tf_ko_table))
length(rownames(pk_ko_table))

# names of genes measured for both TF and PK experiments
overlap_names = rownames(tf_ko_table)[rownames(tf_ko_table) %in% rownames(pk_ko_table)]
# get single KOs
tf_names = colnames(tf_ko_table)[colnames(tf_ko_table) %in% overlap_names]
pk_names = colnames(pk_ko_table)[colnames(pk_ko_table) %in% overlap_names]
cat(length(tf_names), length(pk_names), file="n_tf_pk.txt", sep='\n')

# how many of the KOs do we have measurements for?
sum(colnames(tf_ko_table) %in% rownames(tf_ko_table))
sum(colnames(tf_ko_table) %in% rownames(pk_ko_table))
sum(colnames(pk_ko_table) %in% rownames(tf_ko_table))
sum(colnames(pk_ko_table) %in% rownames(pk_ko_table))

# 5 proteins are both transcription factor and protein kinase
both_names = tf_names[tf_names %in% pk_names]
cat("avg corr for tfpk", mean(diag(cor(tf_ko_table[overlap_names, both_names], pk_ko_table[overlap_names, both_names]))), '\n')
# they are not really correlated so we keep them as both TF and PK

# get names of genes that are not KOed
other_names = overlap_names[!(overlap_names %in% tf_names | overlap_names %in% pk_names)]

# change the . notation to plus for multi ko
colnames(pk_ko_table) = gsub("\\.", "+", colnames(pk_ko_table))
# get the names from double or triple KO experiments
multi_ko_names = colnames(pk_ko_table)[grepl('\\+', colnames(pk_ko_table))]
# make sure all KOs are found as measurements
for (experiment in strsplit(multi_ko_names, "\\+")) {
    stopifnot(all(experiment %in% overlap_names))
}

# all unique names that we can use along axis 0
all_names = c(tf_names, pk_names, other_names)

# create the gene measurement table for all overlap names with 1 experiment in each column
# order is tf, pk, multi
genes = cbind(tf_ko_table[all_names, tf_names], 
              pk_ko_table[all_names, pk_names], 
              pk_ko_table[all_names, multi_ko_names])

rownames(genes)[grep("\\.", rownames(genes))]
# these entries ending in .1 are created since the index has to be a unique identifier.

write.csv(genes, file="gene.csv")
write.table(genes, file="gene.mat", row.names=F, col.names=F)

# ko with diagonal first
ko = outer(rownames(genes), colnames(genes), "==")
rownames(ko) = rownames(genes)
colnames(ko) = colnames(genes)
# the values not equal to TRUE are just the renamed from "both"
rownames(genes)[1:(length(tf_names) + length(pk_names))][!diag(ko)[1:(length(tf_names) + length(pk_names))]]
# we correct them
diag(ko)[1:(length(tf_names) + length(pk_names))] = TRUE

# add the multi KOs
for (experiment in multi_ko_names) {
    for (name in strsplit(experiment, "\\+")) {
        ko[name, experiment] = TRUE
    }
}

# convert to int
ko[ko] = 1
write.csv(ko, file="ko.csv")




