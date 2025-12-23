
from pyspark.sql import SparkSession
from pyspark.sql.functions import col, round, sum as spark_sum
import sys
import os

def main():
    RAW_DATA_PATH = "/mnt/ccf_online_stage1_train.csv"
    if not os.path.exists(RAW_DATA_PATH):
        print(f"[ERROR] 原始数据文件不存在：{RAW_DATA_PATH}", file=sys.stderr)
        sys.exit(1)
    spark = SparkSession.builder \
        .appName("MerchantPositiveRatio_SparkSQL") \
        .master("local[*]")  
        .getOrCreate()
    spark.sparkContext.setLogLevel("WARN")  # 减少冗余日志
    print("[INFO] SparkSession 初始化成功")

    try:
        raw_df = spark.read.csv(
            path=RAW_DATA_PATH,
            header=True,
            inferSchema=True,
            encoding="utf-8"
        )

        online_consumption_df = raw_df \
            .filter(col("Merchant_id").isNotNull() & (col("Merchant_id") != "")) \
            .groupBy("Merchant_id") \
            .agg(
                spark_sum(
                    when(
                        (col("Date").isNull() | (col("Date") == "")) & 
                        (col("Coupon_id").isNotNull() & (col("Coupon_id") != "")), 
                        1
                    ).otherwise(0)
                ).alias("negative_count"),
                spark_sum(
                    when(
                        (col("Date").isNotNull() & (col("Date") != "")) & 
                        (col("Coupon_id").isNull() | (col("Coupon_id") == "")), 
                        1
                    ).otherwise(0)
                ).alias("normal_count"),

                spark_sum(
                    when(
                        (col("Date").isNotNull() & (col("Date") != "")) & 
                        (col("Coupon_id").isNotNull() & (col("Coupon_id") != "")), 
                        1
                    ).otherwise(0)
                ).alias("positive_count")
            )

        online_consumption_df.createOrReplaceTempView("online_consumption_table")
        print(f"[INFO] online_consumption_table 表构建完成，共统计 {online_consumption_df.count()} 个商家")
        print("[INFO] online_consumption_table 表前5行数据：")
        online_consumption_df.select("Merchant_id", "negative_count", "normal_count", "positive_count").show(5)

        top10_positive_df = spark.sql("""
            SELECT 
                Merchant_id,
                ROUND(positive_count / (negative_count + normal_count + positive_count), 4) AS positive_ratio,
                positive_count,
                (negative_count + normal_count + positive_count) AS total_count
            FROM online_consumption_table
            WHERE (negative_count + normal_count + positive_count) > 0
            ORDER BY positive_ratio DESC
            LIMIT 10
        """)

        print("\n" + "=" * 80)
        print("正样本比例最高的前10个商家（格式：<Merchant_id> <正样本比例> <正样本数量> <总样本数量>）")
        print("=" * 80)
        top10_positive_df.show(truncate=False) 
        output_path = "/mnt/top10_merchant_positive_ratio"
       
        if os.path.exists(output_path):
            import shutil
            shutil.rmtree(output_path)
        top10_positive_df.write.csv(
            path=output_path,
            header=True,
            mode="overwrite",
            encoding="utf-8"
        )
        print(f"\n[INFO] 前10名商家结果已保存至：{output_path}")


        total_merchants = spark.sql("SELECT COUNT(*) FROM online_consumption_table WHERE (negative_count + normal_count + positive_count) > 0").first()[0]
        print(f"\n[INFO] 统计汇总：")
        print(f" - 有效统计商家总数：{total_merchants}（总样本数>0）")
        print(f" - 最高正样本比例：{top10_positive_df.first()['positive_ratio']}（商家ID：{top10_positive_df.first()['Merchant_id']}）")

    except Exception as e:
        print(f"[ERROR] 程序运行异常：{str(e)}", file=sys.stderr)
        raise
    finally:
        spark.stop()
        print(f"\n[INFO] SparkSession 已关闭，程序结束")

if __name__ == "__main__":
    main()