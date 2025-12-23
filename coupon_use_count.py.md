# coupon_use_count.py


from pyspark import SparkConf, SparkContext
import sys

def main():
    INPUT_FILE_PATH = "D:/data/ccf_online_stage1_train.csv"
    OUTPUT_DIR_PATH = "D:/result/coupon_use_count"

    conf = SparkConf() \
        .setAppName("CouponUseCount_RDD_Analysis") \
    sc = SparkContext(conf=conf)
    sc.setLogLevel("WARN") 

    try:
    
        print(f"[INFO] 开始读取数据集：{INPUT_FILE_PATH}")
        raw_rdd = sc.textFile(INPUT_FILE_PATH)
        print(f"[INFO] 数据集读取成功，总记录数：{raw_rdd.count()}")

        
        valid_coupon_rdd = raw_rdd \
            # 跳过CSV表头（表头格式：user_id,merchant_id,coupon_id,discount_rate,date_received,date,...）
            .filter(lambda line: not line.strip().startswith("user_id")) \
            # 按逗号分割字段，处理空行（避免分割后字段缺失）
            .map(lambda line: line.strip().split(",")) \
            .filter(lambda fields: len(fields) >= 6)  # 确保至少包含6个核心字段
            # 过滤条件：coupon_id非空（有优惠券）且date非空（已使用优惠券消费）
            .filter(lambda fields: fields[2].strip() != "" and fields[5].strip() != "") \
            # 映射为键值对：(优惠券ID, 1)，用于后续聚合计数
            .map(lambda fields: (fields[2].strip(), 1))

    
        print("[INFO] 开始统计优惠券使用次数...")
        result_rdd = valid_coupon_rdd \
            .reduceByKey(lambda a, b: a + b)  # 按优惠券ID聚合，累加使用次数
            .sortBy(lambda x: x[1], ascending=False)  # 按使用次数降序排序

        print(f"[INFO] 开始保存完整结果至：{OUTPUT_DIR_PATH}")
        result_rdd.saveAsTextFile(OUTPUT_DIR_PATH)
        print(f"[INFO] 完整结果保存成功！输出目录包含分区文件（part-*）")

        print("\n" + "=" * 70)
        print("                          Top 10 优惠券使用次数排名")
        print("=" * 70)
        print(f"{'排名':<6}{'优惠券ID':<25}{'使用次数':<10}{'备注':<15}")
        print("-" * 70)
        top10_coupons = result_rdd.take(10)
        for idx, (coupon_id, count) in enumerate(top10_coupons, 1):
            print(f"{idx:<6}{coupon_id:<25}{count:<10}{'热门优惠券' if count >= 1000 else '普通优惠券'}")
        print("=" * 70)

        total_coupon_types = result_rdd.count()
        print(f"\n[INFO] 统计完成！核心信息汇总：")
        print(f" - 有效使用优惠券的记录数：{valid_coupon_rdd.count()}")
        print(f" - 涉及的优惠券类型总数：{total_coupon_types}")
        print(f" - 最高使用次数：{top10_coupons[0][1]}（优惠券ID：{top10_coupons[0][0]}）")

    except FileNotFoundError:
        print(f"[ERROR] 致命错误：找不到输入文件！请检查路径：{INPUT_FILE_PATH}", file=sys.stderr)
    except PermissionError:
        print(f"[ERROR] 权限错误：无法访问输入文件或写入输出目录！请检查读写权限", file=sys.stderr)
    except Exception as e:
        print(f"[ERROR] 程序运行异常：{str(e)}", file=sys.stderr)
        raise  # 打印完整异常堆栈，方便调试
    finally:
        sc.stop()
        print(f"\n[INFO] SparkContext已成功关闭，程序结束")

if __name__ == "__main__":
    main()
```
