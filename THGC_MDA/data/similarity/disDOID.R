disease = read.csv("D:/R/RR/DOID.csv", header = T)
library(DOSE)
DOID <- disease$DOID
do <- c(DOID)
a <- do
b <- do
a <- as.vector(a)
b <- as.vector(b)
s <- doSim(a, b, measure = "Wang")
s[is.na(s)] = 0
write.csv(s, "D:/R/RR/DoSE.csv", row.names = F)
library(openxlsx)
write.xlsx(s, "D:/R/RR/disease_DOsim.xlsx")